"""Real-time Video Analysis Stream Loop"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from feature_matcher import FeatureMatcher
from tracker import MotionDetector, Tracker

OUTPUT_DIR = Path(__file__).parent.parent / "output"
WINDOW = "A3-2 Tracker"
COLORS = [(80, 200, 80), (60, 160, 255), (255, 150, 60), (200, 90, 220), (60, 220, 220), (90, 90, 240)]


def read_image(path):
    """한글 경로에서도 이미지를 읽는다."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {path}")
    return image


def put_text(frame, text, position, color=(255, 255, 255), scale=0.6):
    # 밝은 배경에서도 읽히도록 글자 뒤에 검은 바탕을 깐다.
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = position
    cv2.rectangle(frame, (x - 2, y - h - 3), (x + w + 2, y + base), (0, 0, 0), -1)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_tracks(frame, tracks):
    for track in tracks:
        if track.missing:
            continue
        color = COLORS[track.id % len(COLORS)]
        x, y, w, h = track.box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.circle(frame, tuple(int(v) for v in track.center), 4, color, -1)
        cv2.polylines(frame, [np.int32(track.path)], False, color, 2, cv2.LINE_AA)
        put_text(frame, f"ID {track.id}", (x, max(y - 8, 15)), color)


def draw_target(frame, result):
    if result.found:
        cv2.polylines(frame, [result.corners.astype(np.int32)], True, (0, 0, 255), 3, cv2.LINE_AA)
        put_text(frame, "TARGET DETECTED", (10, 80), (0, 0, 255), 0.9)


def save_frame(frame, number):
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}_f{number}.png"
    cv2.imencode(".png", frame)[1].tofile(path)
    print(f"저장: {path}")


def run(args):
    capture = cv2.VideoCapture(0 if args.webcam else str(args.video))
    if not capture.isOpened():
        sys.exit("영상을 열 수 없습니다. 파일 경로나 카메라 권한을 확인하세요.")

    detector = MotionDetector(args.learning_rate, args.min_area)
    tracker = Tracker(args.max_distance, args.max_missing, args.use_velocity, args.use_size)
    matcher = FeatureMatcher(read_image(args.target), args.feature) if args.target else None
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30
    frame_time = 0 if args.webcam else 1 / source_fps
    writer, fps, number, paused, shown = None, 0.0, 0, False, None
    last = time.perf_counter()

    while True:
        if not paused:
            ok, frame = capture.read()
            if not ok:
                break
            number += 1
            tracks = tracker.update(detector.detect(frame))
            shown = frame.copy()
            draw_tracks(shown, tracks)
            if matcher:
                draw_target(shown, matcher.find(frame))

            # 파일은 원래 속도로 재생하고, 처리가 느리면 기다리지 않는다.
            wait = frame_time - (time.perf_counter() - last)
            if wait > 0 and not args.no_window:
                time.sleep(wait)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / (now - last) if fps else 1 / (now - last)
            last = now
            put_text(shown, f"FPS {fps:.1f}  frame {number}", (10, 25))
            put_text(shown, "q quit  s save  p pause", (10, 50), scale=0.5)

            if args.save:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    size = shown.shape[1], shown.shape[0]
                    writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), source_fps, size)
                writer.write(shown)

        if args.no_window:
            continue
        cv2.imshow(WINDOW, shown)
        if args.show_mask:
            cv2.imshow("Motion Mask", detector.mask)
        key = cv2.waitKey(30 if paused else 1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            save_frame(shown, number)
        if key == ord("p"):
            paused = not paused
            last = time.perf_counter()

    capture.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"처리한 프레임 {number}개, 부여한 ID {tracker.next_id - 1}개")


def parse_args():
    parser = argparse.ArgumentParser(description="움직이는 객체 추적과 특정 물체 재인식")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="영상 파일 경로")
    source.add_argument("--webcam", action="store_true", help="웹캠 사용")
    parser.add_argument("--target", type=Path, help="찾을 물체의 사진")
    parser.add_argument("--feature", choices=["orb", "sift"], default="orb")
    parser.add_argument("--learning-rate", type=float, default=0.002, help="배경 학습률(0~1)")
    parser.add_argument("--min-area", type=int, default=800, help="무시할 최소 면적")
    parser.add_argument("--max-distance", type=float, default=80, help="같은 객체로 볼 최대 거리")
    parser.add_argument("--max-missing", type=int, default=20, help="ID를 지우기 전 기다릴 프레임 수")
    parser.add_argument("--use-velocity", action="store_true", help="속도 예측 규칙 사용")
    parser.add_argument("--use-size", action="store_true", help="크기 비교 규칙 사용")
    parser.add_argument("--show-mask", action="store_true", help="움직임 마스크 창 표시")
    parser.add_argument("--save", type=Path, help="결과 영상을 저장할 경로(mp4)")
    parser.add_argument("--no-window", action="store_true", help="창 없이 처리")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
