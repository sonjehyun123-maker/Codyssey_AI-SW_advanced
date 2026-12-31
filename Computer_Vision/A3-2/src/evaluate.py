"""테스트 영상의 정답과 비교해 추적과 특징점 매칭 성능을 잰다."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from feature_matcher import FeatureMatcher
from main import read_image
from make_test_videos import TARGET_PATH, VIDEO_DIR, make_background, paste_target
from tracker import MotionDetector, Tracker

NAMES = {"single": "단일 객체 이동", "crossing": "두 객체 겹침", "pause": "객체 일시 정지", "light": "조명 변화"}
LEARNING_RATES = [0.0002, 0.002, 0.02]
RULES = {"거리만": {}, "+ 속도 예측": dict(use_velocity=True), "+ 크기 비교": dict(use_size=True),
         "+ 속도 + 크기": dict(use_velocity=True, use_size=True)}
SWITCH_FRAMES, FAIL_FRAMES, MIN_IOU = 5, 10, 0.3


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def track_video(name, learning_rate, rules):
    """영상 전체를 추적해 프레임마다 {ID: 박스}를 모은다."""
    detector, tracker = MotionDetector(learning_rate), Tracker(**rules)
    capture, frames = cv2.VideoCapture(str(VIDEO_DIR / f"{name}.mp4")), []
    while True:
        ok, frame = capture.read()
        if not ok:
            return frames
        frames.append({t.id: t.box for t in tracker.update(detector.detect(frame)) if t.missing == 0})


def assign(objects, tracks, previous):
    """정답 사람과 추적 ID를 일대일로 잇되 직전 짝이 유효하면 유지한다."""
    pairs = {n: i for n, i in previous.items()
             if n in objects and i in tracks and iou(objects[n]["box"], tracks[i]) >= MIN_IOU}
    scores = sorted(((iou(o["box"], box), n, i) for n, o in objects.items() for i, box in tracks.items()), reverse=True)
    for score, name, track_id in scores:
        if score >= MIN_IOU and name not in pairs and track_id not in pairs.values():
            pairs[name] = track_id
    return pairs


def longest_runs(values):
    """같은 값이 이어진 구간을 (값, 길이) 목록으로 묶는다."""
    runs = []
    for value in values:
        if runs and runs[-1][0] == value:
            runs[-1][1] += 1
        else:
            runs.append([value, 1])
    return runs


def score_event(event, truth, tracks):
    """이벤트 하나의 ID Switch 수, 추적 실패 수, 가림 프레임 수를 센다."""
    ids, missed, hidden, pairs = {}, {}, 0, {}
    for number in range(event["start"], event["end"]):
        objects = truth[number]
        pairs = assign(objects, tracks[number], pairs)
        boxes = {name: o["box"] for name, o in objects.items()}
        touching = len(boxes) == 2 and iou(*boxes.values()) > 0
        for name, item in objects.items():
            # 50% 넘게 가려졌거나 화면 가장자리에 걸친 프레임은 세지 않는다.
            x, _, w, _ = item["box"]
            if item["visible"] <= 0.5:
                hidden += 1
                continue
            if x <= 0 or x + w >= 640:
                continue
            missed.setdefault(name, []).append(name not in pairs)
            # 겹친 동안에는 누구의 ID인지 정할 수 없어 떨어져 있을 때만 비교한다.
            if name in pairs and not touching:
                ids.setdefault(name, []).append(pairs[name])

    switches = sum(max(0, len(longest_runs([v for v, n in longest_runs(values) if n >= SWITCH_FRAMES])) - 1)
                   for values in ids.values())
    failures = sum(is_missed and length >= FAIL_FRAMES
                   for values in missed.values() for is_missed, length in longest_runs(values))
    lost = sum(sum(values) for values in missed.values())
    total = sum(len(values) for values in missed.values())
    return {"label": event["label"], "start": event["start"], "end": event["end"], "switches": switches,
            "failures": failures, "hidden": hidden, "lost": lost, "total": total}


def evaluate(name, learning_rate=0.002, rules=None):
    truth = json.loads((VIDEO_DIR / f"{name}.json").read_text(encoding="utf-8"))
    tracks = track_video(name, learning_rate, rules or {})
    return [score_event(event, truth["frames"], tracks) for event in truth["events"]]


def count(rows, key):
    return sum(row[key] > 0 for row in rows)


def held(rows):
    return 1 - sum(r["lost"] for r in rows) / sum(r["total"] for r in rows)


def place_card(card, condition, trial):
    """조건에 맞게 카드를 놓은 화면을 만든다."""
    rng = np.random.default_rng(100 + trial)
    background, sign = make_background(rng), 1 if trial % 2 == 0 else -1
    kind, amount = condition
    pose = {"spin": dict(angle=sign * amount), "tilt": dict(tilt=sign * amount)}.get(kind, {})
    frame, mask = paste_target(background, card.astype(np.float32), (320, 240), **pose)
    if kind == "cover":
        ys, xs = np.nonzero(mask)
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        w, h = int((x2 - x1) * amount / 100), int((y2 - y1) * amount / 100)
        # 왼쪽, 오른쪽, 위, 아래에서 번갈아 가린다.
        side = [(x1, y1, x1 + w, y2), (x2 - w, y1, x2, y2), (x1, y1, x2, y1 + h), (x1, y2 - h, x2, y2)][trial % 4]
        frame[side[1]:side[3], side[0]:side[2]] = (90, 110, 130)
    if kind == "dark":
        frame *= amount / 100
    return np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)


CONDITIONS = {"정면": ("front", 0), "화면 안 30도 회전": ("spin", 30), "화면 안 60도 회전": ("spin", 60),
              "옆으로 30도 비틀기": ("tilt", 30), "옆으로 60도 비틀기": ("tilt", 60), "옆으로 75도 비틀기": ("tilt", 75),
              "30% 가림": ("cover", 30), "50% 가림": ("cover", 50), "밝기 30%": ("dark", 30)}


def evaluate_features(method, trials=8):
    cv2.setRNGSeed(0)
    card = read_image(TARGET_PATH)
    matcher, rows = FeatureMatcher(card, method), []
    for label, condition in CONDITIONS.items():
        results = [matcher.find(place_card(card, condition, trial)) for trial in range(trials)]
        rows.append((label, len(matcher.points), np.mean([r.scene_points for r in results]),
                     np.mean([r.inliers for r in results]), sum(r.found for r in results), trials))
    return rows


def evaluate_target_video(method):
    """영상 구간마다 TARGET DETECTED가 뜬 프레임 수를 센다."""
    cv2.setRNGSeed(0)
    matcher = FeatureMatcher(read_image(TARGET_PATH), method)
    phases = json.loads((VIDEO_DIR / "target.json").read_text(encoding="utf-8"))
    capture, found, started = cv2.VideoCapture(str(VIDEO_DIR / "target.mp4")), [], time.perf_counter()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        found.append(matcher.find(frame).found)
    speed = len(found) / (time.perf_counter() - started)
    return [(p["label"], found[p["start"]:p["end"]]) for p in phases], speed


def print_table(header, rows):
    print("| " + " | ".join(header) + " |\n|" + " --- |" * len(header))
    for row in rows:
        print("| " + " | ".join(str(value) for value in row) + " |")


def main():
    if not (VIDEO_DIR / "target.json").exists():
        sys.exit("테스트 영상이 없습니다. python src/make_test_videos.py를 먼저 실행하세요.")

    with ProcessPoolExecutor() as pool:
        rates = {(n, r): pool.submit(evaluate, n, r) for r in LEARNING_RATES for n in NAMES}
        rules = {label: pool.submit(evaluate, "crossing", 0.002, rule) for label, rule in RULES.items()}
        features = {m: pool.submit(evaluate_features, m) for m in ("orb", "sift")}
        targets = {m: pool.submit(evaluate_target_video, m) for m in ("orb", "sift")}

    base = {name: rates[name, 0.002].result() for name in NAMES}
    print("## 1. 추적 성능 (학습률 0.002, 거리만 사용)\n")
    print_table(["상황", "테스트 횟수", "ID Switch 발생", "추적 실패 발생", "추적 유지율", "50% 이상 가림"],
                [(NAMES[n], len(r), count(r, "switches"), count(r, "failures"), f"{held(r):.1%}",
                  f"{sum(e['hidden'] for e in r)}프레임") for n, r in base.items()])

    print("\n## 2. 이벤트별 기록\n")
    print_table(["영상명", "조건", "프레임 범위", "ID Switch 수", "실패 수", "놓친 프레임"],
                [(f"{n}.mp4", e["label"], f"{e['start']}-{e['end'] - 1}", e["switches"], e["failures"],
                  f"{e['lost']}/{e['total']}") for n, r in base.items() for e in r])

    print("\n## 3. 배경 학습률 비교 (ID Switch 발생 / 추적 실패 발생 / 추적 유지율)\n")
    print_table(["상황"] + [str(rate) for rate in LEARNING_RATES],
                [[NAMES[n]] + [f"{count(r, 'switches')} / {count(r, 'failures')} / {held(r):.1%}"
                               for r in (rates[n, rate].result() for rate in LEARNING_RATES)] for n in NAMES])

    print("\n## 4. 겹침 규칙 비교 (ID Switch 발생)\n")
    rows = []
    for label, job in rules.items():
        result = job.result()
        groups = [[e for e in result if e["label"] == kind] for kind in ("지나침", "되돌아감")]
        rows.append([label] + [f"{count(g, 'switches')}/{len(g)}" for g in groups + [result]])
    print_table(["규칙", "지나침", "되돌아감", "전체"], rows)

    for number, method in enumerate(("orb", "sift"), 5):
        print(f"\n## {number}. 특징점 매칭: {method.upper()} (조건마다 8장 평균)\n")
        print_table(["조건", "등록 사진 특징점", "화면 특징점", "매칭된 특징점", "매칭률", "검출"],
                    [(label, points, f"{scene:.0f}", f"{hit:.0f}", f"{hit / points:.1%}", f"{ok}/{n}")
                     for label, points, scene, hit, ok, n in features[method].result()])

    print("\n## 7. 대상 물체 영상 (검출한 프레임 / 전체)\n")
    phases = {method: job.result()[0] for method, job in targets.items()}
    print_table(["구간", "ORB", "SIFT"], [(label, f"{sum(a)}/{len(a)}", f"{sum(b)}/{len(b)}")
                                        for (label, a), (_, b) in zip(phases["orb"], phases["sift"])])


if __name__ == "__main__":
    main()
