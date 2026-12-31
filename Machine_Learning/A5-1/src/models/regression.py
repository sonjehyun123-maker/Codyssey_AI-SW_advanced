"""Credit Score Regression (Ridge/Lasso Alpha tuning)"""
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from data_gen import RANDOM_STATE
from data_loader import make_preprocessor

ALPHAS = [0.01, 0.1, 1, 10, 100]
WIDE_ALPHAS = [1e3, 1e4, 1e5]  # Ridge의 축소를 눈으로 보기 위한 추가 값


def make_regressor(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def reference_models():
    return {"평균만 예측": make_regressor(DummyRegressor()), "규제 없음(OLS)": make_regressor(LinearRegression())}


def tune(model_class, X, y):
    """5-fold 교차 검증으로 RMSE가 가장 작은 alpha를 고른다."""
    folds = KFold(5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        make_regressor(model_class()), {"model__alpha": ALPHAS},
        scoring="neg_root_mean_squared_error", cv=folds,
    )
    return search.fit(X, y)


def coefficient_path(model_class, alphas, X, y):
    """alpha마다 다시 학습해 (alpha, 계수, 모델)을 돌려준다."""
    path = []
    for alpha in alphas:
        model = make_regressor(model_class(alpha=alpha)).fit(X, y)
        path.append((alpha, model.named_steps["model"].coef_, model))
    return path


def predict_score(model, X):
    """신용 점수의 범위인 0~1000을 벗어나지 않게 예측한다."""
    return np.clip(model.predict(X), 0, 1000)


def score_regression(model, X, y):
    predicted = predict_score(model, X)
    return {
        "RMSE": root_mean_squared_error(y, predicted),
        "MAE": mean_absolute_error(y, predicted),
        "R2": r2_score(y, predicted),
    }
