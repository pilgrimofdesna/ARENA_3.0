"""⑤의 배관: 문장 하나에서 뉴런마다 점수를 매기고, 뉴런을 지워 본다. 읽지 않아도 된다.

    q = Question(model, tok, "The key near the cabinets", good=" is", bad=" are", layer=17)
    q.m                       # logit(good) − logit(bad), 마지막 token
    q.a, q.direct, q.relp, q.grad      # 뉴런마다의 활성과 점수 셋 [F]
    q.change([12, 40])        # 이 뉴런들을 마지막 token에서 0으로 만들었을 때 m이 얼마나 변하나
"""
from __future__ import annotations

import numpy as np
import torch

import neuron_lab as nl


class Question:
    """문장 하나와 견줄 두 답. m = logit(good) − logit(bad)를 마지막 token에서 읽는다."""

    def __init__(self, model, tok, text: str, good: str, bad: str, layer: int):
        self.model, self.layer = model, layer
        self.ids = tok(text, return_tensors="pt").input_ids.to(model.device)
        self.good, self.bad = (tok.encode(w, add_special_tokens=False)[0] for w in (good, bad))
        out = nl.relp_attribution(model, self.ids, self.metric, layer_ids=None)
        self.relp, self.completeness = out["attr_neuron"][layer], out["total_embed_allpos"] / out["metric"]
        self._gradient()

    def metric(self, logits):
        return logits[..., self.good] - logits[..., self.bad]

    def _gradient(self):
        """모델의 보통 기울기로 매긴 점수와, 쓰기 벡터가 두 logit으로 바로 가는 길만 센 점수."""
        kept, down, norm = {}, nl.layers(self.model)[self.layer].mlp.down_proj, self.model.model.norm

        def hold(module, args):
            kept["a"] = args[0].detach().requires_grad_(True)
            return (kept["a"],)

        handles = [down.register_forward_pre_hook(hold), norm.register_forward_pre_hook(lambda module, args: kept.update(x=args[0][0, -1].detach().float()))]
        try:
            with torch.enable_grad():
                m = self.metric(self.model(self.ids).logits[0, -1].float())
                grad = torch.autograd.grad(m, kept["a"])[0][0, -1]
        finally:
            for h in handles:
                h.remove()
        a, W_U = kept["a"][0, -1].detach().float(), self.model.lm_head.weight
        read = (W_U[self.good] - W_U[self.bad]).float() * norm.weight.float() * torch.rsqrt(kept["x"].pow(2).mean() + norm.variance_epsilon)
        self.m, self.a = float(m.detach()), a.cpu().numpy()
        self.grad = (a * grad.float()).detach().cpu().numpy()
        self.direct = (a * (down.weight.float().T @ read)).detach().cpu().numpy()

    def change(self, *sets) -> np.ndarray:
        """모음마다, 그 뉴런들을 마지막 token에서 0으로 만들었을 때 m의 변화. 뉴런 번호 하나도 모음이다."""
        mask = torch.ones(len(sets), len(self.a), dtype=torch.bool, device=self.model.device)
        for row, s in zip(mask, sets):
            row[torch.as_tensor(np.atleast_1d(s).copy(), device=self.model.device)] = False

        def edit(module, args):
            a = args[0].clone()
            a[:, -1] = a[:, -1] * mask
            return (a,)

        handle = nl.layers(self.model)[self.layer].mlp.down_proj.register_forward_pre_hook(edit)
        try:
            with torch.inference_mode():
                logits = self.model(self.ids.expand(len(sets), -1)).logits[:, -1].float()
        finally:
            handle.remove()
        return self.metric(logits).cpu().numpy() - self.m
