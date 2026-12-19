import json
import time
import yaml
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from src.visual_pruner import select_salient_tokens, chartqa_relaxed_match

def run_single_sample(model, processor, image, question: str, prune_ratio: float, max_new_tokens: int):
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": f"Answer the chart question concisely with only the final value or phrase.\nQuestion: {question}"},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)

    input_ids = inputs["input_ids"]
    pixel_values = inputs.get("pixel_values", None)
    image_grid_thw = inputs.get("image_grid_thw", None)
    image_token_id = model.config.image_token_id

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        # 1) Build multimodal embeddings (version-safe across transformers v4 & v5)
        inputs_embeds = model.get_input_embeddings()(input_ids)
        if pixel_values is not None:
            visual_mod = getattr(model, "visual", None) or getattr(model.model, "visual")
            vis_dtype = next(visual_mod.parameters()).dtype
            vis_out = visual_mod(pixel_values.to(vis_dtype), grid_thw=image_grid_thw)
            image_embeds = vis_out if isinstance(vis_out, torch.Tensor) else (
                getattr(vis_out, "pooler_output", None) if getattr(vis_out, "pooler_output", None) is not None else vis_out[0]
            )
            image_mask = (input_ids == image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds.to(inputs_embeds.dtype))

        # 2) Prune redundant visual tokens before LLM decoder layers
        n_orig = int(input_ids.shape[1])
        keep_idx = select_salient_tokens(inputs_embeds, input_ids, image_token_id, prune_ratio)
        pruned_embeds = inputs_embeds[:, keep_idx, :]
        pruned_mask = torch.ones((1, pruned_embeds.shape[1]), dtype=torch.long, device=model.device)
        n_kept = int(pruned_embeds.shape[1])

        # 3) Prefill forward pass -> exact TTFT measurement
        prefill_out = model(inputs_embeds=pruned_embeds, attention_mask=pruned_mask, use_cache=True)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        # 4) Greedy decode remaining tokens using KV-Cache
        next_tok = torch.argmax(prefill_out.logits[:, -1, :], dim=-1, keepdim=True)
        past_kv = prefill_out.past_key_values
        gen_ids = [int(next_tok.item())]
        eos_id = processor.tokenizer.eos_token_id

        for _ in range(max_new_tokens - 1):
            if gen_ids[-1] == eos_id:
                break
            step_out = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
            next_tok = torch.argmax(step_out.logits[:, -1, :], dim=-1, keepdim=True)
            past_kv = step_out.past_key_values
            gen_ids.append(int(next_tok.item()))

        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    pred_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return pred_text, ttft_ms, total_ms, peak_vram_gb, n_orig, n_kept

def main():
    with open("configs/pruning_bench.yaml") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    vlm_id = cfg["model"]["vlm_id"]
    print(f"Loading VLM: {vlm_id} ...", flush=True)
    processor = AutoProcessor.from_pretrained(vlm_id, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
    model = Qwen2VLForConditionalGeneration.from_pretrained(vlm_id, dtype=torch.float16, device_map="auto")
    model.eval()

    ds = load_dataset(cfg["experiment"]["dataset_id"], split="test").shuffle(seed=cfg["seed"])
    samples = ds.select(range(cfg["experiment"]["n_eval"]))

    summary_rows = []
    base_ttft = None

    for ratio in cfg["experiment"]["pruning_ratios"]:
        print(f"Evaluating pruning ratio = {int(ratio*100)}% on {len(samples)} ChartQA samples...", flush=True)
        hits, ttfts, totals, vrams, orig_toks, kept_toks = [], [], [], [], [], []
        for row in samples:
            img = row["image"].convert("RGB")
            q = row["query"]
            gold = row["label"][0] if isinstance(row["label"], list) else str(row["label"])
            pred, ttft_ms, total_ms, vram_gb, n_o, n_k = run_single_sample(
                model, processor, img, q, ratio, cfg["model"]["max_new_tokens"]
            )
            hits.append(100.0 if chartqa_relaxed_match(pred, gold) else 0.0)
            ttfts.append(ttft_ms)
            totals.append(total_ms)
            vrams.append(vram_gb)
            orig_toks.append(n_o)
            kept_toks.append(n_k)

        med_ttft = float(np.median(ttfts))
        if base_ttft is None:
            base_ttft = med_ttft
        speedup = base_ttft / max(med_ttft, 1e-3)

        summary_rows.append({
            "Pruning_Ratio": f"{int(ratio*100)}%",
            "Relaxed_Acc (%)": round(float(np.mean(hits)), 2),
            "Avg_Seq_Tokens": round(float(np.mean(kept_toks)), 1),
            "P50_TTFT (ms)": round(med_ttft, 2),
            "TTFT_Speedup": f"{speedup:.2f}x",
            "Peak_VRAM (GB)": round(float(np.max(vrams)), 3),
        })

    with open("results/phase1_vlm_pruning.json", "w") as f:
        json.dump({"model_id": vlm_id, "n_eval": len(samples), "summary_rows": summary_rows}, f, indent=2)

    print("\n=== Table 1: VLM Visual Token Pruning Ablation (ChartQA, N=40) ===")
    print(pd.DataFrame(summary_rows).to_markdown(index=False))

if __name__ == "__main__":
    main()
