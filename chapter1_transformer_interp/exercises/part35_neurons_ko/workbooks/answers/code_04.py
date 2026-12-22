"""④ Cell 12의 기준 구현. 답이 들어 있으므로 빈칸을 채우기 전에는 열지 않는다."""
import torch


def near_miss(s, token, strong_tokens, p90):
    """조용한데(s < p90) token은 강한 예문의 것과 같은 자리."""
    return (s < p90) & torch.isin(token, strong_tokens)


def recovery(kl_value, kl_zero):
    """합끼리 나눈다. 문항마다 비를 구하면, 0을 넣어도 거의 변하지 않는 문항이 분모에서 터진다."""
    return 1 - kl_value.sum() / kl_zero.sum()


def chance_agreement(yes_1, yes_2):
    """둘 다 예일 확률 + 둘 다 아니오일 확률."""
    q1, q2 = yes_1.float().mean(), yes_2.float().mean()
    return q1 * q2 + (1 - q1) * (1 - q2)
