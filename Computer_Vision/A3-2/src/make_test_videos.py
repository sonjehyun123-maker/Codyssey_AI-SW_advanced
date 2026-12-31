"""정답 위치를 아는 테스트 영상 5개를 만든다."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
VIDEO_DIR = ROOT / "videos"
TARGET_PATH = ROOT / "targets" / "target.png"
WIDTH, HEIGHT, FPS, GAP = 640, 480, 30, 25
SHIRTS = [(60, 60, 190), (180, 110, 40), (70, 150, 70), (40, 170, 200), (150, 70, 140), (90, 90, 90)]


def make_background(rng):
    """벽, 바닥, 가구가 있는 고정 배경을 그린다."""
    image = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    image[:230] = (185, 190, 188)
    image[230:] = np.linspace(110, 150, HEIGHT - 230)[:, None, None]
    for x in range(-200, WIDTH + 200, 80):
        cv2.line(image, (x, HEIGHT), (320 + (x - 320) // 2, 230), (95, 100, 105), 1, cv2.LINE_AA)
    cv2.rectangle(image, (60, 60), (170, 150), (205, 170, 130), -1)
    cv2.rectangle(image, (430, 90), (590, 228), (90, 115, 140), -1)
    for y in (125, 160, 195):
        cv2.line(image, (430, y), (590, y), (60, 80, 100), 2)
    texture = cv2.GaussianBlur(rng.normal(0, 14, image.shape[:2]).astype(np.float32), (0, 0), 2)
    return image + texture[:, :, None] * 2


def draw_person(shape, x, foot, height, shirt, step):
    """사람 모양과 그 자리를 표시한 마스크를 그린다."""
    image, mask = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.uint8)
    x, foot, h = int(x), int(foot), height
    swing = int(np.sin(step * 0.35) * h * 0.09)
    head, neck, hip = int(foot - h * 0.9), int(foot - h * 0.8), int(foot - h * 0.42)
    for canvas, colors in ((image, [(70, 55, 45), shirt, (120, 150, 200)]), (mask, [255] * 3)):
        for side in (-1, 1):
            cv2.line(canvas, (x + side * h // 16, hip), (x + side * swing, foot), colors[0], h // 9)
        cv2.ellipse(canvas, (x, (neck + hip) // 2), (h // 7, (hip - neck) // 2 + h // 20), 0, 0, 360, colors[1], -1)
        cv2.circle(canvas, (x, head), h // 11, colors[2], -1)
    return image, mask


def render(background, people, light, rng):
    """먼 사람부터 겹쳐 그리고 사람마다 정답 박스와 보이는 비율을 구한다."""
    frame, masks = background.copy(), {}
    for person in sorted(people, key=lambda p: p["foot"]):
        # 바닥에 옅은 그림자를 먼저 깐다.
        shade = np.zeros(frame.shape[:2], np.float32)
        center = int(person["x"]) + person["height"] // 5, int(person["foot"])
        cv2.ellipse(shade, center, (person["height"] // 4, 7), 0, 0, 360, 1.0, -1)
        frame *= (1 - 0.3 * cv2.GaussianBlur(shade, (0, 0), 2))[:, :, None]
        image, mask = draw_person(frame.shape[:2], person["x"], person["foot"], person["height"],
                                  person["shirt"], person["step"])
        frame[mask > 0] = image[mask > 0]
        for other in masks.values():
            other["visible"][mask > 0] = 0
        masks[person["name"]] = {"full": mask, "visible": mask.copy()}

    objects = {}
    for name, m in masks.items():
        if m["full"].any():
            objects[name] = {"box": list(cv2.boundingRect(m["full"])),
                             "visible": round(float((m["visible"] > 0).sum() / (m["full"] > 0).sum()), 3)}
    noisy = frame * light + rng.normal(0, 3, frame.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8), objects


def person(name, x, foot, index, step):
    return {"name": name, "x": x, "foot": foot, "height": int(120 + (foot - 330) * 0.35),
            "shirt": SHIRTS[index % len(SHIRTS)], "step": step}


def single_scene():
    """한 사람이 화면을 가로지르는 이벤트 10개."""
    events = []
    for i in range(10):
        speed, foot, left = 7.5 + i % 4 * 0.8, 340 + i * 12, i % 2 == 0

        def people(t, i=i, speed=speed, foot=foot, left=left):
            x = -40 + speed * t if left else WIDTH + 40 - speed * t
            return [person(f"P{i}", x, foot, i, t)]
        events.append(("왼쪽에서" if left else "오른쪽에서", 90, people, None))
    return events


def crossing_scene():
    """두 사람이 겹쳤다가 지나치거나 되돌아가는 이벤트 10개."""
    events = []
    for i in range(10):
        turn_back, gap, speed = i % 2 == 1, 6 + i // 2 * 6, 6.0 + i // 2

        def people(t, i=i, turn_back=turn_back, gap=gap, speed=speed):
            walked = speed * t
            if turn_back:
                # 서로 겹친 자리에서 만난 뒤 왔던 길로 돌아간다.
                meet = 355
                walked = min(walked, 2 * meet - walked)
            return [person(f"A{i}", -40 + walked, 360, i, t),
                    person(f"B{i}", WIDTH + 40 - walked, 360 + gap, i + 2, t)]
        events.append(("되돌아감" if turn_back else "지나침", int(720 / speed), people, None))
    return events


def pause_scene():
    """걷다가 1~5초 멈춘 뒤 다시 걷는 이벤트 5개."""
    events = []
    for i in range(5):
        stop, hold = 25 + i * 10, (i + 1) * 30

        def people(t, i=i, stop=stop, hold=hold):
            moved = min(t, stop) + max(0, t - stop - hold)
            return [person(f"P{i}", -40 + 8.5 * moved, 350 + i * 20, i, moved)]
        events.append((f"{i + 1}초 정지", 90 + hold, people, None))
    return events


def light_scene():
    """걷는 동안 조명이 갑자기 또는 천천히 바뀌는 이벤트 5개."""
    changes = [("갑자기 밝아짐", 1.0, 1.3, 1), ("천천히 어두워짐", 1.3, 1.0, 120), ("갑자기 어두워짐", 1.0, 0.7, 1),
               ("천천히 밝아짐", 0.7, 1.0, 120), ("갑자기 조금 밝아짐", 1.0, 1.1, 1)]
    events = []
    for i, (label, start, end, length) in enumerate(changes):
        def people(t, i=i):
            return [person(f"P{i}", -40 + 4.2 * t, 350 + i * 18, i, t * 0.6)]

        def light(t, start=start, end=end, length=length):
            return start + (end - start) * min(max(t - 30, 0) / length, 1)
        events.append((label, 170, people, light))
    return events


def write_video(name, scene, seed):
    events = scene()
    rng = np.random.default_rng(seed)
    background = make_background(rng)
    writer = cv2.VideoWriter(str(VIDEO_DIR / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    truth = {"events": [], "frames": []}
    # 배경을 먼저 익히도록 빈 화면 1초로 시작한다.
    for _ in range(FPS):
        writer.write(render(background, [], 1.0, rng)[0])
        truth["frames"].append({})
    for label, length, people, light in events:
        start = len(truth["frames"])
        for t in range(length):
            frame, objects = render(background, people(t), light(t) if light else 1.0, rng)
            writer.write(frame)
            truth["frames"].append(objects)
        truth["events"].append({"label": label, "start": start, "end": len(truth["frames"])})
        # 앞 사람의 ID가 다음 이벤트로 넘어가지 않도록 빈 화면을 둔다.
        for _ in range(GAP):
            writer.write(render(background, [], light(length) if light else 1.0, rng)[0])
            truth["frames"].append({})
    writer.release()
    (VIDEO_DIR / f"{name}.json").write_text(json.dumps(truth, ensure_ascii=False), encoding="utf-8")
    print(f"{name}.mp4: {len(truth['frames'])}프레임, {len(truth['frames']) / FPS:.0f}초, 이벤트 {len(events)}개")


def make_target(rng):
    """글자와 도형이 많은 카드 그림을 그린다."""
    card = np.full((300, 220, 3), (225, 235, 240), np.uint8)
    for _ in range(45):
        x, y = int(rng.integers(5, 215)), int(rng.integers(60, 290))
        color, size = tuple(int(c) for c in rng.integers(20, 220, 3)), int(rng.integers(6, 20))
        if rng.random() < 0.5:
            cv2.circle(card, (x, y), size, color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(card, (x, y), (x + size, y + size), color, -1)
    cv2.rectangle(card, (0, 0), (219, 50), (60, 40, 30), -1)
    cv2.putText(card, "TARGET 32", (12, 36), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    for i, word in enumerate(["OpenCV", "ORB+SIFT", "TRACK ME"]):
        cv2.putText(card, word, (20, 120 + i * 65), cv2.FONT_HERSHEY_DUPLEX, 0.95, (20, 20, 20), 2, cv2.LINE_AA)
    return card


def warp_target(card, angle=0, tilt=0, scale=1.0):
    """화면 안에서 돌리기(angle)와 옆으로 비틀기(tilt)를 적용하는 3x3 변환을 만든다."""
    h, w = card.shape[:2]
    a, b, focal = np.radians(angle), np.radians(tilt), 600.0
    spin = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    turn = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rotation = turn @ spin
    camera = np.diag([focal, focal, 1.0])
    # 카드 평면(z=0)의 점을 돌린 뒤 카메라에서 focal만큼 떨어진 곳에 놓는다.
    plane = np.column_stack([rotation[:, 0], rotation[:, 1], [0, 0, focal / scale]])
    return camera @ plane @ np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])


def paste_target(frame, card, center, **pose):
    """배경 위에 카드를 붙인 그림과 카드가 놓인 자리를 돌려준다."""
    shift = np.array([[1, 0, center[0]], [0, 1, center[1]], [0, 0, 1.0]])
    matrix, size = shift @ warp_target(card, **pose), (frame.shape[1], frame.shape[0])
    warped = cv2.warpPerspective(card, matrix, size, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), matrix, size) > 127
    result = frame.copy()
    result[mask] = warped[mask]
    return result, mask


def write_target_video(card, seed):
    """카드가 나타나 돌고 비틀리고 사라지는 영상을 만든다."""
    rng = np.random.default_rng(seed)
    background = make_background(rng)
    writer = cv2.VideoWriter(str(VIDEO_DIR / "target.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    phases = [("카드 없음", 60, None), ("정면 이동", 90, lambda t: dict(angle=0, tilt=0)),
              ("화면 안 회전 0~90도", 90, lambda t: dict(angle=t, tilt=0)),
              ("옆으로 비틀기 0~80도", 90, lambda t: dict(angle=0, tilt=80 * t / 90)), ("카드 없음", 60, None)]
    truth, number = [], 0
    for label, length, pose in phases:
        truth.append({"label": label, "start": number, "end": number + length, "present": pose is not None})
        for t in range(length):
            frame = background
            if pose:
                x = 220 + 2 * t if label == "정면 이동" else 400
                frame, _ = paste_target(background, card.astype(np.float32), (x, 240), **pose(t))
            writer.write(np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8))
            number += 1
    writer.release()
    (VIDEO_DIR / "target.json").write_text(json.dumps(truth, ensure_ascii=False), encoding="utf-8")
    print(f"target.mp4: {number}프레임, {number / FPS:.0f}초")


if __name__ == "__main__":
    VIDEO_DIR.mkdir(exist_ok=True)
    TARGET_PATH.parent.mkdir(exist_ok=True)
    card = make_target(np.random.default_rng(5))
    cv2.imencode(".png", card)[1].tofile(TARGET_PATH)
    scenes = [("single", single_scene, 1), ("crossing", crossing_scene, 2),
              ("pause", pause_scene, 3), ("light", light_scene, 4)]
    # 영상마다 난수 시드가 따로라 동시에 만들어도 결과가 같다.
    with ProcessPoolExecutor() as pool:
        jobs = [pool.submit(write_video, *scene) for scene in scenes]
        jobs.append(pool.submit(write_target_video, card, 6))
        for job in jobs:
            job.result()
