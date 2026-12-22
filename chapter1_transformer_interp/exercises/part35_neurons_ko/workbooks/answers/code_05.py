"""⑤ Cell 11의 기준 구현. 답이 들어 있으므로 빈칸을 채우기 전에는 열지 않는다."""
import torch


def direct_score(a, W_down, read):
    """쓰기 벡터는 W_down의 열이다. 그래서 전치해서 read와 곱한다."""
    return a * (W_down.T @ read)


def half(product):
    """둘을 더하면 값은 그대로다. 기울기는 .detach()가 없는 쪽으로만 흐르므로 절반이 된다."""
    return 0.5 * product + 0.5 * product.detach()


def pick(score, K):
    """가장 양수인 것부터. 절댓값을 쓰면 반대편을 미는 뉴런이 섞인다."""
    return torch.argsort(score, descending=True)[:K]
