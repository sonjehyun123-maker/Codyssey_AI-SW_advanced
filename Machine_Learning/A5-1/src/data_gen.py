"""공식 안내의 생성 규칙대로 가상 고객 10,000명을 만들어 finance_data.csv로 저장한다."""
from pathlib import Path

import numpy as np
import pandas as pd

N_SAMPLES = 10000
RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "finance_data.csv"


def generate():
    # 난수를 뽑는 순서가 바뀌면 데이터도 달라지므로 순서를 유지한다.
    np.random.seed(RANDOM_STATE)
    df = pd.DataFrame({
        "age": np.random.randint(20, 70, N_SAMPLES),
        "annual_income": np.random.normal(5000, 2000, N_SAMPLES).round(0),  # 단위: 만원
        "spending_score": np.random.randint(1, 100, N_SAMPLES),
        "debt_ratio": np.random.uniform(0, 1, N_SAMPLES).round(2),
        "credit_card_count": np.random.randint(1, 10, N_SAMPLES),
        "overdue_count_6m": np.random.poisson(0.5, N_SAMPLES),
    })
    df["annual_income"] = df["annual_income"].clip(lower=1500)

    # 신용 점수: 소득이 높을수록 오르고 연체와 부채가 많을수록 내려간다.
    df["credit_score"] = (
        300
        + (df["annual_income"] / 100) * 3
        - (df["overdue_count_6m"] * 50)
        - (df["debt_ratio"] * 100)
        + np.random.normal(0, 30, N_SAMPLES)
    )
    df["credit_score"] = df["credit_score"].clip(0, 1000).round(0)

    # 연체 여부: 점수 하위 15% 중 약 80%만 연체로 표시한다.
    threshold = df["credit_score"].quantile(0.15)
    df["is_overdue"] = np.where((df["credit_score"] < threshold) & (np.random.rand(N_SAMPLES) > 0.2), 1, 0)
    return df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def main():
    df = generate()
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"데이터 생성 완료: {DATA_PATH}")
    print(f"전체 샘플 수: {len(df)}")
    print(f"연체(1) 비율: {df['is_overdue'].mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
