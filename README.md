# KV-Prune-VLM: Text-Guided Visual Token Pruning & Multimodal Latency/VRAM Profiling

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Multimodal-Qwen2--VL--2B-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED.svg)](docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end **Efficient Multimodal Systems & VLM Inference Benchmarking Engine** that evaluates **Text-Guided Visual Token Pruning** on `Qwen/Qwen2-VL-2B-Instruct` over `ChartQA` ($N = 40$), profiling exact **Time-To-First-Token (TTFT)**, **Peak CUDA VRAM**, and **Relaxed Accuracy** trade-offs—packaged with a containerized **FastAPI** pruning profiler microservice and automated CI.

---

## 1. System Architecture

```text
[Chart Image + Text Query]
            │
            ▼
[Qwen2-VL Vision Encoder (ViT)] ──► [Visual Embeddings + Text Embeddings]
                                                    │
                                                    ▼
                                  [Text-Guided Cosine Similarity Pruner]
                                  (Retains all text + Top-(1-r) visual tokens)
                                                    │
                                                    ▼
                                  [LLM Decoder Prefill (KV-Cache) & Decode]
                                                    │
                                                    ▼
                          [FastAPI /prune/profile & CUDA TTFT/VRAM Profiler]
```

---

## 2. Experimental Results (`ChartQA`, $N = 40$, NVIDIA T4 GPU)

Visual tokens were ranked by cosine similarity against the mean text-prompt embedding and pruned at ratios $r \in \{0\%, 25\%, 50\%, 75\%\}$ prior to the LLM decoder prefill stage, preserving original sequence ordering and all text/special tokens.

![KV-Prune-VLM Benchmark](assets/vlm_pruning_benchmark.png)

### Table 1: Visual Token Pruning Ablation — Accuracy, Sequence Length, TTFT & Peak VRAM

| Pruning Ratio | ChartQA Relaxed Acc (%) | Avg Seq Tokens | P50 TTFT (ms) | TTFT Speedup | Peak CUDA VRAM (GB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0%` (Dense Baseline)** | **67.50** | 531.5 | 305.88 | `1.00x` | 4.314 |
| `25%` | 50.00 | 411.7 | 292.22 | `1.05x` | 4.276 |
| `50%` | 40.00 | 292.6 | 284.47 | `1.08x` | 4.237 |
| `75%` | 25.00 | **173.6** | **274.71** | **`1.11x`** | **4.221** |

---

## 3. Key Systems & Research Findings

1. **OCR & Chart-Dense Tasks Are Highly Sensitive to Naive Cosine Pruning:** Compressing the decoder sequence length by **67.3%** (`531.5` $\rightarrow$ `173.6` tokens at 75% pruning) caused ChartQA relaxed accuracy to drop sharply from **67.5%** to **50.0%** (at 25%) and **25.0%** (at 75%). Unlike natural-image captioning, chart reasoning depends on fine-grained numeric labels and axis ticks that are easily discarded by embedding-level cosine scoring.
2. **Amdahl's Law Bottleneck in VLM Prefill (`1.11x` TTFT Ceiling):** Despite removing up to 75% of visual tokens before the LLM decoder, end-to-end P50 TTFT improved by only **`1.11x`** (`305.88 ms` $\rightarrow$ `274.71 ms`) and Peak VRAM dropped by **`~93 MB`** (`4.314` $\rightarrow$ `4.221 GB`). At ~500 visual tokens, the Vision Encoder (`ViT`) and static model weights dominate total latency and memory—demonstrating that meaningful VLM speedups require *intra-ViT* token merging/pruning or higher-resolution regimes (2,000+ visual tokens).
3. **Production-Ready Profiling & Testing:** The token selection kernel preserves strict positional ordering and text-token integrity, verified via automated `pytest` unit tests and exposed through a Dockerized FastAPI service (`/prune/profile`, `/health`).

---

## 4. Quickstart: Docker Compose, FastAPI & Unit Tests

### Launch VLM Pruning Profiler API
```bash
git clone [https://github.com/MirpouryaRezaeisani/kv-prune-vlm.git](https://github.com/MirpouryaRezaeisani/kv-prune-vlm.git)
cd kv-prune-vlm
docker-compose up --build -d

# Health check
curl http://localhost:8000/health

# Profile token compression & pruner overhead
curl -X POST "http://localhost:8000/prune/profile" \
  -H "Content-Type: application/json" \
  -d '{"n_visual_tokens": 480, "n_text_tokens": 50, "prune_ratio": 0.50}'
```

### Run Automated Pruner & API Tests
```bash
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install fastapi uvicorn pydantic numpy pyyaml pytest httpx
PYTHONPATH=. pytest -v
```
