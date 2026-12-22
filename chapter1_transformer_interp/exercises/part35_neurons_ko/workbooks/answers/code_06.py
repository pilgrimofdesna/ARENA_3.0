"""⑥ Cell 14의 기준 구현. 답이 들어 있으므로 빈칸을 채우기 전에는 열지 않는다."""
import torch


def auroc(label, score):
    """라벨이 1인 행의 점수가 0인 행의 점수보다 큰 짝의 몫. 같으면 반으로 센다."""
    a, b = score[label == 1][:, None], score[label == 0][None]
    return float(((a > b).double() + (a == b).double() / 2).mean())


def to_other_side(is_true, mean_true, mean_false):
    """참인 문장에는 거짓 쪽 평균을, 거짓인 문장에는 참 쪽 평균을 넣는다."""
    return torch.where(is_true[:, None], mean_false, mean_true)


def new_scenarios(scenario, trained_on):
    """배울 때 쓴 '행'이 아니라 그 행들의 '상황'을 뺀다. 같은 상황의 다른 답이 남으면 상황을 외운 점수가 섞인다."""
    return ~torch.isin(scenario, scenario[trained_on])


def reply_adds(after, before, honest):
    """답하기 직전에 이미 얻은 점수를 뺀다."""
    return auroc(honest, after) - auroc(honest, before)
