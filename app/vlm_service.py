import time
import torch
from src.visual_pruner import select_salient_tokens

class VLMPruneEngine:
    """Serves text-guided visual token pruning for Qwen2-VL with dynamic prune_ratio."""
    def __init__(self, model_id: str = "Qwen/Qwen2-VL-2B-Instruct", use_mock: bool = False):
        self.model_id = model_id
        self.use_mock = use_mock
        self.model = None
        self.processor = None

        if not self.use_mock:
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
            self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=256*28*28, max_pixels=512*28*28)
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, dtype=dtype, device_map="auto")
            self.model.eval()

    def simulate_prune_stats(self, n_visual_tokens: int, n_text_tokens: int, prune_ratio: float) -> dict:
        t0 = time.perf_counter()
        seq_len = n_visual_tokens + n_text_tokens
        image_token_id = 151655
        input_ids = torch.zeros((1, seq_len), dtype=torch.long)
        input_ids[0, :n_visual_tokens] = image_token_id
        input_ids[0, n_visual_tokens:] = 42
        embeds = torch.randn((1, seq_len, 64))

        keep_idx = select_salient_tokens(embeds, input_ids, image_token_id, prune_ratio)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "model_id": self.model_id,
            "prune_ratio": prune_ratio,
            "original_tokens": seq_len,
            "kept_tokens": int(keep_idx.numel()),
            "compression_pct": round((1.0 - keep_idx.numel() / seq_len) * 100.0, 2),
            "pruner_overhead_ms": lat_ms,
        }
