"""[뉴런을 읽기 ②] 장난감 superposition 모델 (CPU용).

Elhage et al. 2022, *Toy Models of Superposition*의 설정을 ARENA 1.5.4 §1·§2·§5의 순서로 다시 짰다. 코드는 새로 썼다.

    특징 x ∈ [0,1]^n  (각 특징은 확률 1−S로 켜지고, 켜지면 균등분포 값)
    은닉 h = W x       (비특권 기저) 또는 h = ReLU(W x)  (특권 기저: 은닉 좌표마다 ReLU)
    복원 x' = ReLU(Wᵀ h + b)
    손실 = Σ_i I_i (x_i − x'_i)²  (I_i = 중요도)

여러 설정(instance)을 한 번에 학습한다. W: [instance, m, n].
"""
from __future__ import annotations

import torch

torch.set_num_threads(4)


def indep_data(n_inst: int, n_feat: int, S):
    """특징이 서로 독립. S: instance마다의 희소도(꺼져 있을 확률)."""
    S = torch.as_tensor(S, dtype=torch.float32)

    def f(bs, g):
        x = torch.rand(bs, n_inst, n_feat, generator=g)
        return x * (torch.rand(bs, n_inst, n_feat, generator=g) > S[None, :, None])

    return f


def group_data(n_inst: int, n_groups: int, size: int, p_on: float):
    """특징이 묶음으로 함께 켜진다. 묶음 하나가 확률 p_on으로 켜지면 그 안의 특징 `size`개가 모두 켜지고 값은 각자 균등분포."""

    def f(bs, g):
        on = (torch.rand(bs, n_inst, n_groups, generator=g) < p_on).float()
        x = torch.rand(bs, n_inst, n_groups, size, generator=g) * on[..., None]
        return x.reshape(bs, n_inst, n_groups * size)

    return f


def forward(W, b, x, priv: bool):
    h = torch.einsum("imf,bif->bim", W, x)
    if priv:
        h = torch.relu(h)
    return h, torch.relu(torch.einsum("imf,bim->bif", W, h) + b)


def train(n_inst, n_feat, m, data, priv=False, imp=None, steps=8000, bs=1024, lr=1e-3, seed=0):
    """Returns W [inst, m, n], b [inst, n], 손실 [inst] (새 batch 8,192개로 잰 값)."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    W = torch.nn.Parameter(torch.randn(n_inst, m, n_feat) * (2 / (m + n_feat)) ** 0.5)
    b = torch.nn.Parameter(torch.zeros(n_inst, n_feat))
    I = torch.ones(n_feat) if imp is None else imp ** torch.arange(n_feat).float()
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        x = data(bs, g)
        _, out = forward(W, b, x, priv)
        loss = (I * (out - x) ** 2).mean((0, 2))
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    with torch.no_grad():
        x = data(8192, g)
        _, out = forward(W, b, x, priv)
        loss = (I * (out - x) ** 2).mean((0, 2))
    return W.detach(), b.detach(), loss


def best_of(seeds, **kw):
    """seed 여러 개로 학습하고 instance마다 손실이 가장 낮은 것을 고른다(나쁜 국소 최솟값을 피하려고)."""
    best = None
    for s in seeds:
        W, b, L = train(seed=s, **kw)
        if best is None:
            best = [W.clone(), b.clone(), L.clone()]
        else:
            m = L < best[2]
            best[0][m], best[1][m], best[2][m] = W[m], b[m], L[m]
    return best


def interference(W):
    """W [m, n]. 특징 i가 다른 특징과 겹치는 정도 Σ_{j≠i} (Ŵ_i · W_j)²."""
    n = W.norm(dim=0)
    G = ((W / n.clamp(min=1e-8)).T @ W) ** 2
    return G.sum(1) - torch.diagonal(G)


def train_sae(W, S, n_lat=20, l1=0.2, steps=10000, lr=3e-3, seed=0):
    """특권 기저 모델의 은닉 h = ReLU(W x)에 SAE를 학습한다. 디코더 방향은 단위 길이로 묶는다.
    Returns dict(W_dec [n_lat, m] 단위 벡터, fvu, alive, L0)."""
    m, n = W.shape
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    data = indep_data(1, n, [S])
    We = torch.nn.Parameter(torch.randn(m, n_lat) * 0.3)
    be = torch.nn.Parameter(torch.zeros(n_lat))
    Wd = torch.nn.Parameter(torch.randn(n_lat, m) * 0.3)
    bd = torch.nn.Parameter(torch.zeros(m))
    opt = torch.optim.Adam([We, be, Wd, bd], lr=lr)
    for _ in range(steps):
        h = torch.relu(data(1024, g)[:, 0] @ W.T)
        Wdn = Wd / Wd.norm(dim=1, keepdim=True)
        z = torch.relu((h - bd) @ We + be)
        loss = ((z @ Wdn + bd - h) ** 2).sum(1).mean() + l1 * z.sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        Wdn = Wd / Wd.norm(dim=1, keepdim=True)
        h = torch.relu(data(8192, g)[:, 0] @ W.T)
        z = torch.relu((h - bd) @ We + be)
        fvu = ((z @ Wdn + bd - h) ** 2).sum() / ((h - h.mean(0)) ** 2).sum()
    return dict(W_dec=Wdn, fvu=float(fvu), alive=int((z > 0).any(0).sum()), L0=float((z > 0).float().sum(1).mean()))


# ---------------------------------------------------------------------------
# v2 확장: SwiGLU vs ReGLU 게이트 누설(Q3), 로제타 뉴런 양극화(BAIR 2026-12)
# ---------------------------------------------------------------------------
def train_gated_toy(
    n_feat: int = 12,
    m: int = 6,
    S: float = 0.85,
    act: str = "swiglu",
    steps: int = 6000,
    bs: int = 1024,
    lr: float = 3e-3,
    seed: int = 0,
) -> dict:
    """게이트 MLP 장난감 모델: h = act_fn(W_gate x) * (W_up x), x' = ReLU(W_down h + b).

    act: "swiglu" | "reglu" | "gelu" | "relu"
    Q3(이중 음수: g < 0, u < 0 -> a > 0) 누설 비율과, 닫힌 게이트(g < 0)를 0으로 잘랐을 때의 손실 증가를 반환한다.
    """
    assert act in ("swiglu", "reglu", "gelu", "relu"), act
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    data = indep_data(1, n_feat, [S])
    scale = (2 / (m + n_feat)) ** 0.5
    Wg = torch.nn.Parameter(torch.randn(m, n_feat) * scale)
    Wu = torch.nn.Parameter(torch.randn(m, n_feat) * scale)
    Wd = torch.nn.Parameter(torch.randn(n_feat, m) * scale)
    b = torch.nn.Parameter(torch.zeros(n_feat))
    params = [Wg, Wd, b] if act in ("gelu", "relu") else [Wg, Wu, Wd, b]
    opt = torch.optim.Adam(params, lr=lr)

    def run(x, zero_closed_gate: bool = False):
        gv = x @ Wg.T
        if act == "swiglu":
            uv = x @ Wu.T
            gate_out = torch.nn.functional.silu(gv)
            if zero_closed_gate:
                gate_out = torch.where(gv > 0, gate_out, torch.zeros_like(gate_out))
            a = gate_out * uv
        elif act == "reglu":
            uv = x @ Wu.T
            a = torch.relu(gv) * uv
        elif act == "gelu":
            uv = torch.ones_like(gv)
            gate_out = torch.nn.functional.gelu(gv)
            if zero_closed_gate:
                gate_out = torch.where(gv > 0, gate_out, torch.zeros_like(gate_out))
            a = gate_out
        else:
            uv = torch.ones_like(gv)
            a = torch.relu(gv)
        out = torch.relu(a @ Wd.T + b)
        return gv, uv, a, out

    for _ in range(steps):
        x = data(bs, g)[:, 0]
        _, _, _, out = run(x)
        loss = ((out - x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        x = data(8192, g)[:, 0]
        gv, uv, a, out = run(x, zero_closed_gate=False)
        loss_full = float(((out - x) ** 2).mean())
        _, _, _, out_cut = run(x, zero_closed_gate=True)
        loss_cut = float(((out_cut - x) ** 2).mean())
        closed = gv < 0
        q1 = float(((gv > 0) & (uv > 0)).float().mean())
        q2 = float(((gv > 0) & (uv < 0)).float().mean())
        q3 = float((closed & (uv < 0) & (a.abs() > 1e-6)).float().mean())
        q4 = float((closed & (uv > 0) & (a.abs() > 1e-6)).float().mean())
        closed_leak_rms = float((a[closed] ** 2).mean().sqrt()) if closed.any() else 0.0
    return dict(
        act=act,
        loss_full=loss_full,
        loss_cut_closed=loss_cut,
        loss_rel_increase=loss_cut / max(loss_full, 1e-12) - 1.0,
        q_frac_nonzero=dict(Q1=q1, Q2=q2, Q3_leak=q3, Q4_leak=q4),
        closed_leak_rms=closed_leak_rms,
    )


def rosetta_polarization_demo(
    m_list: tuple[int, ...] = (8, 16, 32, 64),
    n_feat: int = 128,
    importance_exp: float = 1.5,
    p_base: float = 0.35,
    p_exp: float = 0.9,
    cos_thr: float = 0.95,
    steps: int = 3000,
    bs: int = 512,
    lr: float = 5e-3,
    seed: int = 42,
) -> dict:
    """BAIR·OpenAI(2026-12) 로제타 뉴런 양극화(Neuron Polarization) 장난감 재현.

    언어 분포를 모사해 Zipf형 중요도 I_i = (i+1)^(-importance_exp) 와 발화 확률 p_i = min(0.5, p_base * (i+1)^(-p_exp))를 쓴다.
    은닉 좌표마다 ReLU(특권 기저)를 적용하고 은닉 뉴런 수 M을 키울 때:
      - 빈번·중요한 머리 특징들은 축 정렬된 단의성 뉴런을 차지해 절대 개수가 준선형(지수 0 < β < 1)으로 증가
      - 희귀한 긴 꼬리 특징들은 계속 중첩에 남아, 전체 뉴런 중 단의성 비율(n_mono / M)은 감소한다.
    """
    import numpy as np

    p_on = torch.clamp(p_base * (torch.arange(1, n_feat + 1).float() ** (-p_exp)), max=0.5)
    I_vec = torch.arange(1, n_feat + 1).float() ** (-importance_exp)

    def zipf_data(batch_size, gen):
        x = torch.rand(batch_size, n_feat, generator=gen)
        mask = torch.rand(batch_size, n_feat, generator=gen) < p_on[None, :]
        return x * mask

    rows = []
    for m in m_list:
        g = torch.Generator().manual_seed(seed + m)
        torch.manual_seed(seed + m)
        W = torch.nn.Parameter(torch.randn(m, n_feat) * (2 / (m + n_feat)) ** 0.5)
        b = torch.nn.Parameter(torch.zeros(n_feat))
        opt = torch.optim.AdamW([W, b], lr=lr, weight_decay=0.0)
        for _ in range(steps):
            x = zipf_data(bs, g)
            h = torch.relu(x @ W.T)
            out = torch.relu(h @ W + b)
            loss = (I_vec * (out - x) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            x = zipf_data(4096, g)
            h = torch.relu(x @ W.T)
            out = torch.relu(h @ W + b)
            eval_loss = float((I_vec * (out - x) ** 2).mean())
            # v2.1 fix (F2.1): use signed W.T (do NOT drop negative weights with relu before axis test)
            # and count true single-feature neurons (exactly 1 active aligned feature maps to that neuron).
            V = W.T  # [n_feat, m]
            norms = V.norm(dim=1)
            active = norms > 0.25
            Vn = V[active] / norms[active, None].clamp(min=1e-8)
            max_axis_cos = Vn.abs().max(dim=1).values if len(Vn) else torch.zeros(0)
            if len(Vn):
                best_neuron = Vn.abs().argmax(dim=1)
                aligned_neurons = best_neuron[max_axis_cos > cos_thr].tolist()
                from collections import Counter
                counts_per_n = Counter(aligned_neurons)
                n_mono_neurons = sum(1 for _, c in counts_per_n.items() if c == 1)
                n_mono_features = int((max_axis_cos > cos_thr).sum())
            else:
                n_mono_neurons = 0
                n_mono_features = 0
            # 활성 R² 순도 (상위 1개 특징이 뉴런 분산의 >80% 설명)
            alive = h.std(dim=0) > 1e-3
            if alive.any():
                ha = h[:, alive]
                ha_c = (ha - ha.mean(0)) / (ha.std(0) + 1e-8)
                x_c = (x - x.mean(0)) / (x.std(0) + 1e-8)
                max_r2 = ((ha_c.T @ x_c) / len(x)).pow(2).max(dim=1).values
                n_r2_80 = int((max_r2 > 0.80).sum())
                Wa = W[alive]
                w_pur = Wa.pow(2).max(dim=1).values / (Wa.pow(2).sum(dim=1) + 1e-8)
                n_wpur_80 = int((w_pur > 0.80).sum())
            else:
                n_r2_80 = 0
                n_wpur_80 = 0
            rows.append(
                dict(
                    M=int(m),
                    n_represented=int(active.sum()),
                    n_mono_features=n_mono_features,
                    n_mono_neurons=int(n_mono_neurons),
                    mono_fraction=float(n_mono_neurons / m),
                    n_r2_80=n_r2_80,
                    n_wpur_80=n_wpur_80,
                    wpur_fraction=float(n_wpur_80 / m),
                    loss=eval_loss,
                )
            )
    xs = np.log([r["M"] for r in rows])
    ys = np.log([max(r["n_mono_neurons"], 0.5) for r in rows])
    beta, intercept = np.polyfit(xs, ys, 1)
    y_hat = intercept + beta * xs
    ss_res = float(np.sum((ys - y_hat) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return dict(
        rows=rows,
        power_law_exponent=float(beta),
        power_law_r2=float(r2),
        config=dict(n_feat=n_feat, importance_exp=importance_exp, p_base=p_base, p_exp=p_exp, cos_thr=cos_thr, steps=steps, seed=seed),
    )


def rosetta_multiseed_demo(
    m_list: tuple[int, ...] = (8, 16, 32, 64, 96),
    seeds: tuple[int, ...] = tuple(range(10)),
    **kwargs,
) -> dict:
    """Run rosetta_polarization_demo across multiple seeds and summarize count distribution & beta sign.

    Honest check for F2.1: verifies whether a single-seed positive exponent survives multi-seed replication.
    """
    import numpy as np

    per_seed = []
    counts = {m: [] for m in m_list}
    betas_all = []
    betas_4 = []
    for sd in seeds:
        res = rosetta_polarization_demo(m_list=m_list, seed=sd, **kwargs)
        c_map = {r["M"]: r["n_mono_neurons"] for r in res["rows"]}
        for m in m_list:
            counts[m].append(c_map[m])
        betas_all.append(res["power_law_exponent"])
        # Also fit on first 4 widths if len(m_list) >= 4
        if len(m_list) >= 4:
            xs4 = np.log(list(m_list[:4]))
            ys4 = np.log([max(c_map[m], 0.5) for m in m_list[:4]])
            b4, _ = np.polyfit(xs4, ys4, 1)
            betas_4.append(float(b4))
        per_seed.append(dict(seed=int(sd), counts=[c_map[m] for m in m_list], beta=float(res["power_law_exponent"])))
    summary = {
        str(m): dict(mean=float(np.mean(counts[m])), min=int(np.min(counts[m])), max=int(np.max(counts[m])))
        for m in m_list
    }
    return dict(
        m_list=list(m_list),
        seeds=[int(s) for s in seeds],
        per_seed=per_seed,
        summary_by_m=summary,
        n_negative_beta=int(sum(b < 0 for b in betas_all)),
        beta_range=[float(min(betas_all)), float(max(betas_all))],
        n_negative_beta_first4=int(sum(b < 0 for b in betas_4)) if betas_4 else None,
        beta_first4_range=[float(min(betas_4)), float(max(betas_4))] if betas_4 else None,
    )
