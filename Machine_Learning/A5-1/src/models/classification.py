"""Overdue Prediction Classifier (Random Forest / HistGradientBoosting)"""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data_gen import RANDOM_STATE
from data_loader import make_preprocessor

FOLDS = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

TREE_GRID = {"model__max_depth": [3, 5, 8, 12, None], "model__min_samples_leaf": [1, 5, 20, 50]}
FOREST_GRID = {
    "model__max_depth": [6, 10, None],
    "model__min_samples_leaf": [1, 5, 20],
    "model__max_features": ["sqrt", 0.7],
}
BOOSTING_GRID = {
    "model__learning_rate": [0.03, 0.1],
    "model__max_leaf_nodes": [4, 8, 31],
    "model__max_iter": [100, 200],
}


def make_classifier(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def logistic_models():
    """불균형 처리만 다르게 한 로지스틱 회귀 3개로 처리 효과를 따로 본다."""
    return {
        "로지스틱(처리 없음)": make_classifier(LogisticRegression(max_iter=1000)),
        "로지스틱(class_weight)": make_classifier(LogisticRegression(max_iter=1000, class_weight="balanced")),
        "로지스틱(SMOTE)": SamplingPipeline([
            ("prep", make_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),  # 학습할 때만 동작하고 예측할 때는 건너뛴다.
            ("model", LogisticRegression(max_iter=1000)),
        ]),
    }


def tree_searches():
    """단일 트리와 앙상블 2개를 같은 조건(5-fold, AUC)으로 튜닝한다."""
    options = {"class_weight": "balanced", "random_state": RANDOM_STATE}
    candidates = {
        "결정 트리(단일)": (DecisionTreeClassifier(**options), TREE_GRID),
        "랜덤 포레스트": (RandomForestClassifier(n_estimators=200, **options), FOREST_GRID),
        "HistGradientBoosting": (HistGradientBoostingClassifier(early_stopping=False, **options), BOOSTING_GRID),
    }
    return {
        name: GridSearchCV(make_classifier(model), grid, scoring="roc_auc", cv=FOLDS, n_jobs=-1)
        for name, (model, grid) in candidates.items()
    }


def out_of_fold_proba(model, X, y):
    """각 고객을 학습에 쓰지 않은 모델로 예측해 Train 안에서 기준을 고를 수 있게 한다."""
    return cross_val_predict(model, X, y, cv=FOLDS, method="predict_proba", n_jobs=-1)[:, 1]


def best_f1_threshold(y, proba):
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def total_cost(y, proba, threshold, miss_cost, false_alarm_cost=1):
    _, fp, fn, _ = confusion_matrix(y, proba >= threshold).ravel()
    return int(fn * miss_cost + fp * false_alarm_cost)


def lowest_cost_threshold(y, proba, miss_cost):
    grid = np.arange(0.01, 1.0, 0.01)
    return float(min(grid, key=lambda t: total_cost(y, proba, t, miss_cost)))


def score_classification(y, proba, predicted):
    return {
        "Accuracy": accuracy_score(y, predicted),
        "Precision": precision_score(y, predicted, zero_division=0),
        "Recall": recall_score(y, predicted, zero_division=0),
        "F1": f1_score(y, predicted, zero_division=0),
        "AUC": roc_auc_score(y, proba),
    }
