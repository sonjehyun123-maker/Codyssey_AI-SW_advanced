"""Benchmark Evaluator for A3-1 Document Scanner.

20장의 테스트 이미지에서 검출한 꼭짓점을 정답(ground_truth.json)과 비교하여
정량적 성능(성공/실패/성공률%)을 측정하고 결과 이미지를 output 폴더에 저장합니다.
"""

import json
import os
import sys
from pathlib import Path
import cv2
import numpy as np

# A3-1 프로젝트 루트 경로 기준 설정
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

try:
    from scanner import DocumentScanner, imread_unicode, imwrite_unicode, order_points
except ImportError:
    from src.scanner import DocumentScanner, imread_unicode, imwrite_unicode, order_points


# 정답 영역과 90% 이상 겹쳐야 문서를 제대로 찾은 것으로 본다
IOU_THRESHOLD = 0.9
# 꼭짓점마다 정답과의 거리가 사진 대각선 길이의 3% 이내여야 한다
CORNER_TOLERANCE = 0.03


def compute_iou(pts_a, pts_b, img_shape) -> float:
    """두 사각형이 사진 안에서 겹치는 비율(IoU = 교집합 / 합집합)을 계산."""
    mask_a = np.zeros(img_shape[:2], dtype=np.uint8)
    mask_b = np.zeros(img_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask_a, [np.array(pts_a, dtype=np.int32)], 1)
    cv2.fillPoly(mask_b, [np.array(pts_b, dtype=np.int32)], 1)

    union = np.count_nonzero(mask_a | mask_b)
    return np.count_nonzero(mask_a & mask_b) / union if union > 0 else 0.0


def judge(doc_pts, gt_pts, img_shape):
    """검출 결과를 정답 꼭짓점과 비교하여 (성공 여부, IoU, 판정 내용)을 반환."""
    if doc_pts is None:
        return False, 0.0, "FAIL (사각형을 못 찾음)"
    if gt_pts is None:
        return False, 0.0, "FAIL (문서가 여러 장이라 정답 없음)"

    iou = compute_iou(doc_pts, gt_pts, img_shape)
    if iou < IOU_THRESHOLD:
        return False, iou, "FAIL (엉뚱한 영역을 찾음)"

    # 정렬된 꼭짓점 4개를 정답의 좌상/우상/우하/좌하와 하나씩 비교
    ordered = order_points(doc_pts)
    gt = np.array(gt_pts, dtype=np.float32)
    max_error = np.hypot(img_shape[0], img_shape[1]) * CORNER_TOLERANCE

    if np.linalg.norm(ordered - gt, axis=1).max() <= max_error:
        return True, iou, "SUCCESS"

    # 순서를 돌려서 맞으면 꼭짓점은 찾았지만 결과가 옆으로 눕는 경우
    for shift in range(1, 4):
        rolled = np.roll(ordered, shift, axis=0)
        if np.linalg.norm(rolled - gt, axis=1).max() <= max_error:
            return False, iou, "FAIL (꼭짓점은 맞지만 방향이 돌아감)"

    return False, iou, "FAIL (꼭짓점 위치가 다름)"


def evaluate():
    test_dir = PROJECT_ROOT / "test_images"
    output_dir = PROJECT_ROOT / "output"
    os.makedirs(output_dir, exist_ok=True)

    with open(test_dir / "ground_truth.json", encoding="utf-8") as f:
        ground_truth = json.load(f)

    conditions = [
        ("단순 배경 + 정면", "cond1_simple"),
        ("그림자 있음", "cond2_shadow"),
        ("45도 이상 기울어짐", "cond3_tilted"),
        ("복잡한 배경", "cond4_complex"),
    ]

    scanner = DocumentScanner(
        blur_ksize=5, canny_low=20, canny_high=60, adaptive_block_size=21, adaptive_c=10
    )

    summary = []
    print("\n" + "=" * 70)
    print("A3-1 문서 스캐너 20장 정량 평가 벤치마크 실행")
    print("=" * 70)

    total_tests = 0
    total_success = 0

    for cond_name, prefix in conditions:
        cond_tests = 0
        cond_success = 0

        for i in range(1, 6):
            filename = f"{prefix}_{i}.jpg"
            img_path = test_dir / filename
            if not img_path.exists():
                continue

            cond_tests += 1
            total_tests += 1

            img = imread_unicode(img_path)
            if img is None:
                print(f"[{cond_name}] {filename:20s} -> FAIL (Cannot read image)")
                continue

            res = scanner.scan(img)

            # 성공 판정: 찾은 사각형이 정답 문서 영역과 일치하고 방향도 맞는지
            is_success, iou, status_str = judge(
                res["doc_pts"], ground_truth[filename], img.shape
            )

            if is_success:
                cond_success += 1
                total_success += 1

            # 스캔 결과물 저장
            out_filename = f"eval_{prefix}_{i}_scanned.png"
            if res["scanned"] is not None:
                imwrite_unicode(str(output_dir / out_filename), res["scanned"])

            # 윤곽선 검출 시각화본도 저장
            imwrite_unicode(str(output_dir / f"eval_{prefix}_{i}_contour.png"), res["contour_drawn"])

            print(f"[{cond_name}] {filename:20s} -> IoU {iou:.2f} | {status_str}")

        rate = (cond_success / cond_tests * 100) if cond_tests > 0 else 0
        summary.append(
            {
                "condition": cond_name,
                "tests": cond_tests,
                "success": cond_success,
                "fail": cond_tests - cond_success,
                "rate": rate,
            }
        )

    total_rate = (total_success / total_tests * 100) if total_tests > 0 else 0

    print("\n" + "=" * 70)
    print("20장 정량 평가 결과 요약 표")
    print("=" * 70)
    print(f"{'조건':25s} | {'테스트 수':^8s} | {'성공':^6s} | {'실패':^6s} | {'성공률':^8s}")
    print("-" * 70)
    for s in summary:
        print(
            f"{s['condition']:25s} | {s['tests']:^8d} | {s['success']:^6d} | {s['fail']:^6d} | {s['rate']:>6.1f}%"
        )
    print("-" * 70)
    print(
        f"{'전체 종합':25s} | {total_tests:^8d} | {total_success:^6d} | {total_tests - total_success:^6d} | {total_rate:>6.1f}%"
    )
    print("=" * 70 + "\n")

    return summary


if __name__ == "__main__":
    evaluate()
