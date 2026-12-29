"""4단계: TF-IDF 벡터로 긍정/부정을 분류하고 오분류를 살펴본다.

실행: python src/classify.py
출력: confusion_matrix.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                   # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from tfidf import TfidfNumpy, load_documents

RANDOM_STATE = 42
NAMES = {0: "부정", 1: "긍정"}
PLOT_PATH = Path(__file__).parent.parent / "confusion_matrix.png"


def save_confusion_matrix(cm):
    """한글 폰트가 없는 환경에서도 깨지지 않게 영어 라벨을 쓴다."""
    labels = ["Negative", "Positive"]
    fig, ax = plt.subplots(figsize=(5, 4.2))
    image = ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=color, fontsize=16)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (test set)")
    ax.spines[:].set_visible(False)
    fig.colorbar(image, label="Reviews")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)


def print_errors(test, X_test, y_pred, prob, clf, vocab, count=8):
    """모델이 확신했는데 틀린 순서로, 판단에 영향을 준 단어와 함께 출력한다."""
    words = np.array(list(vocab))
    wrong = np.where(y_pred != test["label"].to_numpy())[0]
    confidence = prob[wrong].max(axis=1)

    print(f"\n=== 오분류 분석 (총 {len(wrong)}개 중 확신도 상위 {count}개) ===")
    for case, i in enumerate(wrong[np.argsort(-confidence, kind="stable")][:count], 1):
        row = test.iloc[i]
        effect = X_test[i] * clf.coef_[0]           # +면 긍정, -면 부정 쪽으로 민다
        top = np.argsort(-np.abs(effect))[:4]
        reasons = ", ".join(f"{words[t]}({effect[t]:+.2f})" for t in top if effect[t] != 0)
        print(f"\n[케이스 {case}] 문서 {row['doc_id']}")
        print(f"예측: {NAMES[y_pred[i]]} ({prob[i].max():.2f}) / 실제: {NAMES[row['label']]}")
        print(f"문서: {row['document']}")
        print(f"영향이 큰 단어: {reasons}")


def main():
    df = load_documents()
    train, test = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )

    # 단어 사전과 IDF는 Train에서만 만든다. Test 정보가 새어 들어가지 않게 하기 위해서다.
    model = TfidfNumpy().fit(train["tokens"].tolist())
    X_train = model.transform(train["tokens"].tolist())
    X_test = model.transform(test["tokens"].tolist())

    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf.fit(X_train, train["label"])
    y_pred = clf.predict(X_test)
    prob = clf.predict_proba(X_test)
    cm = confusion_matrix(test["label"], y_pred)

    print("=== 분류 성능 평가 ===")
    print("모델: Logistic Regression")
    print(f"데이터: Train {len(train)} / Test {len(test)}")
    print(f"정확도: {accuracy_score(test['label'], y_pred):.3f}")
    print(f"F1-Score (macro): {f1_score(test['label'], y_pred, average='macro'):.3f}")
    print(f"혼동 행렬 (행=실제, 열=예측, 순서=부정/긍정):\n{cm}")

    save_confusion_matrix(cm)
    print(f"저장: {PLOT_PATH.name}")
    print_errors(test, X_test, y_pred, prob, clf, model.vocab)


if __name__ == "__main__":
    main()
