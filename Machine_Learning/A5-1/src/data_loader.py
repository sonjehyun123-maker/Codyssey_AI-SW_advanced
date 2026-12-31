"""finance_data.csv Loader & Preprocessor"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_gen import DATA_PATH, RANDOM_STATE

NUMERIC = ["age", "annual_income", "spending_score", "debt_ratio", "overdue_count_6m"]
CATEGORICAL = ["credit_card_count"]
FEATURES = NUMERIC + CATEGORICAL
SCORE = "credit_score"
OVERDUE = "is_overdue"


def load_data(path=DATA_PATH):
    if not path.exists():
        raise SystemExit("데이터가 없습니다. 먼저 src/data_gen.py를 실행하세요.")
    return pd.read_csv(path)


def split_data(df):
    """회귀와 분류가 같은 고객으로 평가되도록 한 번만 8:2로 나눈다."""
    return train_test_split(df, test_size=0.2, stratify=df[OVERDUE], random_state=RANDOM_STATE)


def make_preprocessor():
    """아직 fit하지 않은 전처리기를 만들어 모델 Pipeline 안에서 Train으로만 fit되게 한다."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)],
        verbose_feature_names_out=False,
    )
