"""Baseline vs ML Performance Metrics (Accuracy, F1, AUC)"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_score

from baseline import RuleBaseline
from data_gen import RANDOM_STATE
from data_loader import FEATURES, OVERDUE, SCORE, load_data, split_data
from models import classification as clf
from models import regression as reg

FIGURES = Path(__file__).resolve().parents[1] / "figures"
MISS_COST = 5  # 가정: 연체를 놓친 손해가 정상 고객을 거절한 손해의 5배
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, SUB, GRID = "#191919", "#666666", "#e7e7e7"
# 그래프 글자는 한글 글꼴이 없는 컴퓨터에서도 깨지지 않게 영어로 쓴다.
ENGLISH = {"규칙 기반": "Rules", "로지스틱(처리 없음)": "Logistic", "로지스틱(class_weight)": "Logistic (balanced)",
           "로지스틱(SMOTE)": "Logistic (SMOTE)", "결정 트리(단일)": "Single tree", "랜덤 포레스트": "Random Forest",
           "HistGradientBoosting": "HistGradientBoosting"}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.titlelocation": "left",
    "axes.titlesize": 11, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
})


def show(title, table):
    print(f"\n## {title}")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)


def plot_coefficients(paths):
    main = {"annual_income": BLUE, "overdue_count_6m": ORANGE, "debt_ratio": AQUA}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (name, path) in zip(axes, paths.items()):
        features = path[0][2].named_steps["prep"].get_feature_names_out()
        alphas = [row[0] for row in path]
        coefficients = np.array([row[1] for row in path])
        for i, feature in enumerate(features):
            strong = feature in main
            ax.plot(alphas, coefficients[:, i], marker="o" if strong else None, ms=6, lw=2 if strong else 1,
                    color=main.get(feature, GRAY), label=feature if strong else None, zorder=3 if strong else 2)
        ax.plot([], [], color=GRAY, lw=1, label="other features")
        if name == "Ridge":
            ax.axvspan(200, max(alphas) * 1.6, color="#f3f3f3", zorder=0)
            ax.text(230, 66, "extra range", color=SUB, fontsize=9)
        ax.set(xscale="log", title=f"{name}: coefficients by alpha", xlabel="alpha (log scale)")
    axes[0].set_ylabel("coefficient (points per 1 SD)")
    axes[1].legend(fontsize=9, loc="center left", bbox_to_anchor=(0, 0.72))
    save(fig, "1_coefficient_path.png")


def plot_regression(y, predicted):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.scatter(y, predicted, s=9, color=BLUE, alpha=0.35, linewidths=0)
    ends = [min(y.min(), predicted.min()), max(y.max(), predicted.max())]
    ax.plot(ends, ends, color=INK, lw=1, ls="--")
    ax.set(title="Credit score on the test set", xlabel="actual", ylabel="predicted")
    save(fig, "2_regression_fit.png")


def plot_confusions(y, predictions):
    fig, axes = plt.subplots(1, len(predictions), figsize=(3.5 * len(predictions), 3.6))
    for ax, (title, predicted) in zip(axes, predictions.items()):
        matrix = confusion_matrix(y, predicted)
        share = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for (row, col), count in np.ndenumerate(matrix):
            ax.text(col, row, f"{count}\n{share[row, col]:.0%}", ha="center", va="center",
                    color="white" if share[row, col] > 0.55 else INK)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["normal", "overdue"], yticklabels=["normal", "overdue"],
               xlabel="predicted", ylabel="actual", title=title)
        ax.grid(False)
    save(fig, "3_confusion_matrix.png")


def plot_roc(y, probabilities):
    colors = [GRAY, BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for color, (name, proba) in zip(colors, probabilities.items()):
        fpr, tpr, _ = roc_curve(y, proba)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC {roc_auc_score(y, proba):.3f})")
    ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1, ls="--", label="random (AUC 0.500)")
    ax.set(title="ROC curve on the test set", xlabel="false positive rate", ylabel="true positive rate (recall)")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "4_roc_curve.png")


def plot_importance(importance):
    importance = importance.sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(importance.index, importance, color=BLUE, height=0.6)
    for i, value in enumerate(importance):
        ax.text(value + 0.005, i, f"{value:.3f}", va="center", fontsize=9)
    ax.set(title="Random Forest feature importance", xlabel="share of impurity reduction")
    ax.grid(axis="y", visible=False)
    save(fig, "5_feature_importance.png")


def plot_threshold(y, proba, approve_below, reject_from):
    grid = np.arange(0.01, 1.0, 0.01)
    scores = [clf.score_classification(y, proba, proba >= t) for t in grid]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, color in [("Precision", BLUE), ("Recall", ORANGE), ("F1", AQUA)]:
        ax.plot(grid, [s[name] for s in scores], color=color, lw=2, label=name)
    for value, text in [(approve_below, "approve below"), (reject_from, "reject from")]:
        ax.axvline(value, color=INK, lw=1, ls="--")
        ax.text(value - 0.01, 0.03, f"{text} {value:.2f}", rotation=90, fontsize=9, ha="right")
    ax.set(title="Moving the decision threshold (test set)", xlabel="threshold", ylabel="score", ylim=(0, 1.02))
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, fontsize=9)
    save(fig, "6_threshold.png")


def evaluate_regression(train, test):
    X, y = train[FEATURES], train[SCORE]
    models = {name: model.fit(X, y) for name, model in reg.reference_models().items()}
    for name, model_class in [("Ridge", Ridge), ("Lasso", Lasso)]:
        search = reg.tune(model_class, X, y)
        alpha = search.best_params_["model__alpha"]
        models[f"{name}(alpha={alpha})"] = search.best_estimator_
    show("회귀: 신용 점수 (Test)", pd.DataFrame(
        {name: reg.score_regression(model, test[FEATURES], test[SCORE]) for name, model in models.items()}).T)

    paths = {
        "Ridge": reg.coefficient_path(Ridge, reg.ALPHAS + reg.WIDE_ALPHAS, X, y),
        "Lasso": reg.coefficient_path(Lasso, reg.ALPHAS, X, y),
    }
    rows = []
    for name, path in paths.items():
        features = list(path[0][2].named_steps["prep"].get_feature_names_out())
        for alpha, coef, model in path:
            picked = {f: coef[features.index(f)] for f in ["annual_income", "overdue_count_6m", "debt_ratio", "age"]}
            rows.append({"모델": name, "alpha": f"{alpha:g}", **picked, "0이 된 계수": f"{np.sum(coef == 0)}/{len(coef)}",
                         "Test RMSE": reg.score_regression(model, test[FEATURES], test[SCORE])["RMSE"]})
    show("alpha에 따른 계수 (표준화한 변수 기준)", pd.DataFrame(rows).set_index(["모델", "alpha"]))

    # 표준화한 계수를 원래 단위로 되돌려 데이터 생성 규칙과 비교한다.
    prep, linear = models["규제 없음(OLS)"].named_steps.values()
    scale = prep.named_transformers_["num"].named_steps["scale"].scale_
    raw = pd.Series(linear.coef_[:len(scale)] / scale, index=prep.get_feature_names_out()[:len(scale)])
    print("\n원래 단위의 계수:", ", ".join(f"{k} {v:.4f}" for k, v in raw.items()))

    plot_coefficients(paths)
    best = models[next(name for name in models if name.startswith("Ridge"))]
    plot_regression(test[SCORE], reg.predict_score(best, test[FEATURES]))


def bootstrap_auc_gap(y, first, second, rounds=1000):
    """Test 고객을 다시 뽑아 두 모델의 AUC 차이가 우연인지 95% 구간으로 본다."""
    rng = np.random.default_rng(RANDOM_STATE)
    y = np.asarray(y)
    gaps = []
    for _ in range(rounds):
        pick = rng.integers(0, len(y), len(y))
        gaps.append(roc_auc_score(y[pick], first[pick]) - roc_auc_score(y[pick], second[pick]))
    return roc_auc_score(y, first) - roc_auc_score(y, second), *np.percentile(gaps, [2.5, 97.5])


def evaluate_classification(train, test):
    X, y, X_test, y_test = train[FEATURES], train[OVERDUE], test[FEATURES], test[OVERDUE]
    models = {"규칙 기반": RuleBaseline().fit(X, y)}
    cv_auc = {}
    for name, model in clf.logistic_models().items():
        cv_auc[name] = cross_val_score(model, X, y, scoring="roc_auc", cv=clf.FOLDS).mean()
        models[name] = model.fit(X, y)
    for name, search in clf.tree_searches().items():
        search.fit(X, y)
        cv_auc[name], models[name] = search.best_score_, search.best_estimator_
        print(f"\n{name}: 조합 {len(search.cv_results_['params'])}개 중 {search.best_params_}")

    proba = {name: model.predict_proba(X_test)[:, 1] for name, model in models.items()}
    predicted = {"모두 정상으로 예측": np.zeros(len(y_test), int), **{n: m.predict(X_test) for n, m in models.items()}}
    table = pd.DataFrame({n: clf.score_classification(y_test, proba.get(n, p), p) for n, p in predicted.items()}).T
    table.insert(0, "CV AUC", pd.Series(cv_auc))
    show(f"분류: 기본 기준 0.5 (Test, 규칙은 {models['규칙 기반'].cutoff}점 이상)", table)

    # 기준값은 Train의 교차 검증 예측으로만 정하고 Test에는 그대로 적용한다.
    out_of_fold = {name: clf.out_of_fold_proba(models[name], X, y) for name in cv_auc}
    f1_cut = {name: clf.best_f1_threshold(y, p) for name, p in out_of_fold.items()}
    tuned = {"규칙 기반": table.loc["규칙 기반"].drop("CV AUC")}
    for name, cut in f1_cut.items():
        tuned[name] = {"기준": cut, **clf.score_classification(y_test, proba[name], proba[name] >= cut)}
    show("분류: Train에서 F1이 가장 높은 기준 (Test)", pd.DataFrame(tuned).T[["기준", *table.columns[1:]]])

    best = max(cv_auc, key=cv_auc.get)
    print(f"\n교차 검증 AUC로 고른 모델: {best}")
    print("\nAUC 차이와 95% 구간")
    for first, second in [(best, "규칙 기반"), ("랜덤 포레스트", "결정 트리(단일)"),
                          ("HistGradientBoosting", "결정 트리(단일)"), (best, "HistGradientBoosting")]:
        gap, low, high = bootstrap_auc_gap(y_test, proba[first], proba[second])
        print(f"- {first} - {second}: {gap:+.3f} ({low:+.3f} ~ {high:+.3f})")

    report_policy(y, out_of_fold[best], y_test, proba[best], f1_cut[best], models["규칙 기반"].predict(X_test))

    print("\n고객 2,000명 예측 시간 (전처리 포함, 5회 중앙값)")
    for name, model in models.items():
        times = []
        for _ in range(5):
            start = time.perf_counter()
            model.predict_proba(X_test)
            times.append(time.perf_counter() - start)
        print(f"- {name}: {np.median(times) * 1000:.1f}ms")

    forest = models["랜덤 포레스트"]
    importance = pd.Series(forest.named_steps["model"].feature_importances_,
                           index=forest.named_steps["prep"].get_feature_names_out())
    # 카드 수의 원-핫 9칸은 한 변수이므로 합쳐서 비교한다.
    importance = importance.groupby(lambda n: "credit_card_count" if n.startswith("credit_card") else n).sum()
    show("랜덤 포레스트 특징 중요도", importance.sort_values(ascending=False).to_frame("중요도"))

    plot_confusions(y_test, {
        "Rules": predicted["규칙 기반"],
        "Logistic, no handling": predicted["로지스틱(처리 없음)"],
        "Logistic, balanced": predicted["로지스틱(class_weight)"],
        "Random Forest, balanced": predicted["랜덤 포레스트"],
    })
    plot_roc(y_test, {ENGLISH[n]: proba[n] for n in ["규칙 기반", "로지스틱(class_weight)", "결정 트리(단일)", "랜덤 포레스트"]})
    plot_importance(importance)


def report_policy(y, train_proba, y_test, test_proba, reject_from, rule_predicted):
    """기준값 두 개로 승인, 보류, 거절을 나누고 비용을 비교한다."""
    approve_below = clf.lowest_cost_threshold(y, train_proba, MISS_COST)
    rows = {}
    for name, cut in [("0.5", 0.5), ("F1 기준", reject_from), ("비용 기준", approve_below)]:
        _, fp, fn, tp = confusion_matrix(y_test, test_proba >= cut).ravel()
        rows[name] = {"기준값": cut, "오탐": fp, "미탐": fn, "비용": clf.total_cost(y_test, test_proba, cut, MISS_COST)}
    _, fp, fn, _ = confusion_matrix(y_test, rule_predicted).ravel()
    rows["규칙 기반"] = {"기준값": np.nan, "오탐": fp, "미탐": fn, "비용": fn * MISS_COST + fp}
    show(f"기준값과 비용 (Test, 미탐 {MISS_COST} : 오탐 1 가정)", pd.DataFrame(rows).T)

    decision = np.select([test_proba < approve_below, test_proba >= reject_from], ["승인", "거절"], "보류")
    policy = pd.DataFrame({"결정": decision, "연체": np.asarray(y_test)}).groupby("결정")["연체"].agg(["size", "sum", "mean"])
    show(f"심사 정책: {approve_below:.2f} 미만 승인, {reject_from:.2f} 이상 거절, 사이는 보류",
         policy.rename(columns={"size": "고객 수", "sum": "실제 연체", "mean": "연체율"}).reindex(["승인", "보류", "거절"]))
    plot_threshold(y_test, test_proba, approve_below, reject_from)


def main():
    FIGURES.mkdir(exist_ok=True)
    train, test = split_data(load_data())
    print(f"Train {len(train)}명 (연체 {train[OVERDUE].mean():.2%}), Test {len(test)}명 (연체 {test[OVERDUE].mean():.2%})")
    evaluate_regression(train, test)
    evaluate_classification(train, test)
    print(f"\n그래프 저장: {FIGURES}")


if __name__ == "__main__":
    main()
