import re
import torch
import torch.nn.functional as F

def select_salient_tokens(
    inputs_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    image_token_id: int,
    prune_ratio: float,
) -> torch.Tensor:
    """
    Text-Guided Visual Token Pruning:
    Keeps all text/special tokens and retains Top-(1 - prune_ratio) visual tokens
    ranked by cosine similarity to the mean text prompt embedding.
    Returns sorted 1D keep_indices tensor.
    """
    seq_len = input_ids.shape[1]
    device = input_ids.device

    if prune_ratio <= 0.0:
        return torch.arange(seq_len, device=device)

    is_visual = (input_ids[0] == image_token_id)
    vis_idx = torch.where(is_visual)[0]
    txt_idx = torch.where(~is_visual)[0]

    n_vis = vis_idx.numel()
    if n_vis <= 4 or txt_idx.numel() == 0:
        return torch.arange(seq_len, device=device)

    n_keep = max(4, int(round(n_vis * (1.0 - prune_ratio))))
    if n_keep >= n_vis:
        return torch.arange(seq_len, device=device)

    vis_emb = F.normalize(inputs_embeds[0, vis_idx].float(), dim=-1)
    txt_query = F.normalize(inputs_embeds[0, txt_idx].float().mean(dim=0, keepdim=True), dim=-1)
    scores = torch.matmul(vis_emb, txt_query.T).squeeze(-1)

    top_rel = torch.topk(scores, k=n_keep, largest=True).indices
    kept_vis_idx = vis_idx[top_rel]

    keep_idx = torch.cat([txt_idx, kept_vis_idx], dim=0)
    keep_idx, _ = torch.sort(keep_idx)
    return keep_idx

def chartqa_relaxed_match(pred: str, gold: str, tol: float = 0.05) -> bool:
    """Standard ChartQA relaxed accuracy (exact string match or within 5% numeric tolerance)."""
    p = pred.strip().lower().rstrip(".")
    g = gold.strip().lower().rstrip(".")
    if g in p or p == g:
        return True

    def extract_num(s: str):
        m = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
        return float(m[-1]) if m else None

    p_num = extract_num(p)
    g_num = extract_num(g)
    if p_num is not None and g_num is not None:
        if g_num == 0.0:
            return abs(p_num) < 1e-4
        return abs(p_num - g_num) / abs(g_num) <= tol
    return False
