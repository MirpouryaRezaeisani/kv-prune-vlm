import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.vlm_service import VLMPruneEngine

class PruneProfileRequest(BaseModel):
    n_visual_tokens: int = Field(default=480, ge=16, le=4096)
    n_text_tokens: int = Field(default=50, ge=4, le=512)
    prune_ratio: float = Field(default=0.25, ge=0.0, le=0.90)

engine: VLMPruneEngine | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    mock_flag = os.getenv("VLM_MOCK_MODE", "true").lower() == "true"
    engine = VLMPruneEngine(use_mock=mock_flag)
    yield

app = FastAPI(
    title="KV-Prune-VLM Inference API",
    description="Text-Guided Visual Token Pruning & Multimodal Latency/VRAM Profiler",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_id": engine.model_id if engine else None,
        "mock_mode": engine.use_mock if engine else True,
    }

@app.post("/prune/profile")
def profile_pruning(req: PruneProfileRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="VLMPruneEngine not initialized")
    return engine.simulate_prune_stats(req.n_visual_tokens, req.n_text_tokens, req.prune_ratio)
