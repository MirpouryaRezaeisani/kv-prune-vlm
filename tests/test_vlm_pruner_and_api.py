import torch
from fastapi.testclient import TestClient
from src.visual_pruner import select_salient_tokens, chartqa_relaxed_match
from app.main import app

def test_select_salient_tokens_preserves_text_and_order():
    image_id = 999
    input_ids = torch.tensor([[1, 2] + [image_id] * 40 + [3, 4]])
    embeds = torch.randn(1, 44, 16)

    keep = select_salient_tokens(embeds, input_ids, image_id, prune_ratio=0.50)
    # 4 text tokens + 20 visual tokens = 24 kept tokens, strictly sorted
    assert keep.numel() == 24
    assert torch.all(keep[:-1] < keep[1:])
    for t_idx in [0, 1, 42, 43]:
        assert t_idx in keep.tolist()

def test_chartqa_relaxed_match_logic():
    assert chartqa_relaxed_match("42.5%", "42") is True
    assert chartqa_relaxed_match("The answer is 100.", "100") is True
    assert chartqa_relaxed_match("10", "50") is False

def test_vlm_prune_api_endpoints(monkeypatch):
    monkeypatch.setenv("VLM_MOCK_MODE", "true")
    with TestClient(app) as client:
        r_h = client.get("/health")
        assert r_h.status_code == 200
        assert r_h.json()["status"] == "healthy"

        r_p = client.post("/prune/profile", json={"n_visual_tokens": 400, "n_text_tokens": 50, "prune_ratio": 0.50})
        assert r_p.status_code == 200
        body = r_p.json()
        assert body["original_tokens"] == 450
        assert body["kept_tokens"] == 250
