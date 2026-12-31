"""Text Mining & Sentiment Analysis Main"""
import argparse
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from entity_extractor import PATTERNS, EntityExtractor
from sentiment_analyzer import DOMAIN_LEXICON, LEXICON, SentimentAnalyzer

TEST_DIR = Path(__file__).parent.parent / "tests"
KIND_NAMES = {"email": "이메일", "phone": "전화번호", "date": "날짜", "amount": "금액", "url": "URL"}

# 규칙을 하나씩 추가하면서 성능 변화를 본다.
RULE_STEPS = [
    ("사전 점수만", dict(use_negation=False, use_double_negation=False, use_intensifier=False)),
    ("+ 부정어", dict(use_negation=True, use_double_negation=False, use_intensifier=False)),
    ("+ 이중부정", dict(use_negation=True, use_double_negation=True, use_intensifier=False)),
    ("+ 강조어", dict(use_negation=True, use_double_negation=True, use_intensifier=True)),
]


def load_cases(name):
    return json.loads((TEST_DIR / name).read_text(encoding="utf-8"))


def analyze_text(text):
    """문장 하나에서 정보를 추출하고 감성을 판단해 출력한다."""
    print("=== 정보 추출 ===")
    entities = EntityExtractor().extract(text)
    if not entities:
        print("찾은 정보가 없습니다.")
    for entity in entities:
        print(f"{KIND_NAMES[entity.kind]}: {entity.value}  (원문: {entity.raw})")

    result = SentimentAnalyzer().analyze(text)
    print("\n=== 감성 분석 ===")
    print(f"{result.label} (점수 {result.score:+})")
    for phrase, base, score in result.details:
        print(f"  {phrase}: 사전 {base:+} -> 규칙 적용 {score:+}")


def ratio(part, whole):
    return part / whole if whole else 0.0


def evaluate_extraction():
    """정답과 정규화한 값이 같으면 맞은 것으로 세고 패턴별 정밀도와 재현율을 구한다."""
    cases = load_cases("extraction_cases.json")
    extractor = EntityExtractor()
    counts = {kind: {"tp": 0, "fp": 0, "fn": 0} for kind in KIND_NAMES}
    failures = []

    for case in cases:
        found = {kind: [] for kind in PATTERNS}
        for entity in extractor.extract(case["text"]):
            found[entity.kind].append(entity.value)

        for kind in KIND_NAMES:
            missed = list(case["expected"].get(kind, []))
            wrong = []
            for value in found[kind]:
                if value in missed:
                    missed.remove(value)
                    counts[kind]["tp"] += 1
                else:
                    wrong.append(value)
            counts[kind]["fp"] += len(wrong)
            counts[kind]["fn"] += len(missed)
            if missed or wrong:
                failures.append((kind, case["text"], missed, wrong))

    print(f"=== 정보 추출 평가 (문장 {len(cases)}개) ===")
    for kind, name in KIND_NAMES.items():
        c = counts[kind]
        n_cases = sum(case["target"] == kind for case in cases)
        print(f"{name}: 문장 {n_cases}개, "
              f"정밀도 {ratio(c['tp'], c['tp'] + c['fp']):.3f}, "
              f"재현율 {ratio(c['tp'], c['tp'] + c['fn']):.3f} "
              f"(정답 {c['tp']}, 오검출 {c['fp']}, 누락 {c['fn']})")

    print(f"\n[추출 실패 {len(failures)}건]")
    for kind, text, missed, wrong in failures:
        print(f"- {KIND_NAMES[kind]} | {text} | 누락 {missed} | 오검출 {wrong}")


def evaluate_sentiment(error_count=15):
    """규칙 단계별 정확도와 F1을 비교하고, 모든 규칙을 쓴 결과의 오분류를 출력한다."""
    cases = load_cases("sentiment_cases.json")
    y_true = [1 if case["label"] == 1 else -1 for case in cases]
    domain_words = {word for words in DOMAIN_LEXICON.values() for word in words.split()}

    print(f"\n=== 감성 분석 평가 (리뷰 {len(cases)}개) ===")
    print(f"감성 사전: {len(LEXICON)}단어 (영화 리뷰용 {len(domain_words)}단어 포함)")
    print("정답은 긍정/부정뿐이므로 중립으로 답하면 오답으로 센다.")
    for name, options in RULE_STEPS:
        analyzer = SentimentAnalyzer(**options)
        results = [analyzer.analyze(case["text"]) for case in cases]
        y_pred = [(r.score > 0) - (r.score < 0) for r in results]
        print(f"{name}: 정확도 {accuracy_score(y_true, y_pred):.3f}, "
              f"F1(macro) {f1_score(y_true, y_pred, labels=[-1, 1], average='macro'):.3f}, "
              f"중립 {y_pred.count(0)}개")

    # 아래는 마지막 단계(모든 규칙 적용)의 결과다.
    decided = [(t, p) for t, p in zip(y_true, y_pred) if p != 0]
    print(f"중립을 뺀 {len(decided)}개만 보면 정확도 {ratio(sum(t == p for t, p in decided), len(decided)):.3f}")
    print("혼동 행렬 (행=실제 부정/긍정, 열=예측 부정/중립/긍정):")
    print(confusion_matrix(y_true, y_pred, labels=[-1, 0, 1])[[0, 2]])

    errors = [(case, r) for case, r, t, p in zip(cases, results, y_true, y_pred) if p == -t]
    errors.sort(key=lambda item: -abs(item[1].score))
    print(f"\n[긍정과 부정을 반대로 답한 {len(errors)}건 중 점수가 큰 {error_count}건]")
    for case, result in errors[:error_count]:
        actual = "긍정" if case["label"] == 1 else "부정"
        print(f"- 문서 {case['doc_id']} | 예측 {result.label}({result.score:+}) / 실제 {actual} | {case['text']}")
        print(f"  근거: {result.details}")


def main():
    parser = argparse.ArgumentParser(description="정보 추출과 감성 분석")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="분석할 문장")
    group.add_argument("--evaluate", action="store_true", help="테스트 데이터로 성능 평가")
    args = parser.parse_args()

    if args.evaluate:
        evaluate_extraction()
        evaluate_sentiment()
    else:
        analyze_text(args.text)


if __name__ == "__main__":
    main()
