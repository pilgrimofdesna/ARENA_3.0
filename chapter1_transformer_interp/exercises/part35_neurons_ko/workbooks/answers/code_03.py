"""③ Cell 10의 기준 구현. 답이 들어 있으므로 빈칸을 채우기 전에는 열지 않는다."""
import torch
import torch.nn.functional as F


def keep_top_k(a, k):
    """token마다(마지막 축을 따라) |a|가 큰 k개만 남기고 나머지는 0."""
    keep = torch.zeros_like(a, dtype=torch.bool).scatter_(-1, a.abs().topk(k, dim=-1).indices, True)
    return a * keep


def kl_per_token(logits_before, logits_after):
    """원래 분포 p로 평균 낸 log(p/q). token마다 하나."""
    p, q = logits_before.log_softmax(-1), logits_after.log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1)


def small_half(g):
    """|SiLU(g)|가 작은 절반의 자리가 True."""
    s = F.silu(g).abs()
    return s < s.median()
