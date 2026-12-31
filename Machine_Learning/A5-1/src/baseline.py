"""Rule-based Baseline Decision Model"""
import numpy as np
from sklearn.metrics import f1_score


def risk_points(customer):
    """심사 규칙 7개로 위험 점수를 매긴다. 높을수록 위험하다."""
    points = 0

    # 규칙 1, 2: 최근 연체
    if customer.overdue_count_6m >= 2:
        points += 3
    elif customer.overdue_count_6m == 1:
        points += 1

    # 규칙 3, 4: 소득 (만원)
    if customer.annual_income < 3000:
        points += 2
    elif customer.annual_income < 4500:
        points += 1

    # 규칙 5, 6: 부채 비율
    if customer.debt_ratio >= 0.8:
        points += 2
    elif customer.debt_ratio >= 0.5:
        points += 1

    # 규칙 7: 카드가 많고 소비도 큰 고객
    if customer.credit_card_count >= 7 and customer.spending_score >= 80:
        points += 1

    return points


class RuleBaseline:
    """점수가 기준 이상이면 연체로 예측한다. Train에서는 기준 점수만 고른다."""

    MAX_POINTS = 8

    def __init__(self, cutoff=4):
        self.cutoff = cutoff

    def points(self, X):
        return np.array([risk_points(row) for row in X.itertuples()])

    def fit(self, X, y):
        points = self.points(X)
        self.cutoff = max(range(1, self.MAX_POINTS + 1), key=lambda c: f1_score(y, points >= c, zero_division=0))
        return self

    def predict(self, X):
        return (self.points(X) >= self.cutoff).astype(int)

    def predict_proba(self, X):
        """점수를 0~1로 바꾼 값으로, 순위 비교용이며 실제 확률은 아니다."""
        risk = self.points(X) / self.MAX_POINTS
        return np.column_stack([1 - risk, risk])
