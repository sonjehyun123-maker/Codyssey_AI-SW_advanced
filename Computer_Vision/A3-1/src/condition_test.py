"""그림자와 빛 반사가 문서 검출에 주는 영향을 재는 실험.

검출에 성공하는 사진에 그림자 또는 빛 반사만 합성해 넣고, 몇 장이 계속 성공하는지 셉니다.
다른 조건은 그대로 두므로 그림자와 반사 자체의 영향만 볼 수 있습니다.
"""

import json
import os
import sys
from pathlib import Path
import cv2
import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from evaluate_scanner import judge
from scanner import DocumentScanner, imread_unicode, imwrite_unicode


def add_shadow(image, gt_pts, darkness, softness):
    """종이 중심을 지나는 대각선 한쪽을 어둡게 만든다.

    darkness: 0이면 그대로, 0.7이면 밝기를 70% 줄임
    softness: 그림자 경계가 번지는 폭 (사진 대각선 대비 비율)
    """
    h, w = image.shape[:2]
    cx, cy = np.mean(gt_pts, axis=0)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    distance = ((x - cx) + (y - cy)) / np.sqrt(2)  # 대각선까지의 거리(픽셀)
    width = max(softness * np.hypot(h, w), 1.0)
    shade = np.clip(distance / width + 0.5, 0, 1)
    return np.clip(image * (1 - darkness * shade)[..., None], 0, 255).astype(np.uint8)


def add_glare(image, center, radius_ratio):
    """center에 하얗게 날아간 둥근 빛 반사를 더한다."""
    h, w = image.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    radius = radius_ratio * np.hypot(h, w)
    distance = np.hypot(x - center[0], y - center[1])
    light = 255 * np.clip(2 * (1 - distance / radius), 0, 1)
    return np.clip(image + light[..., None], 0, 255).astype(np.uint8)


def main():
    test_dir = PROJECT_ROOT / "test_images"
    with open(test_dir / "ground_truth.json", encoding="utf-8") as f:
        ground_truth = json.load(f)

    scanner = DocumentScanner()

    def is_success(image, gt_pts):
        return judge(scanner.scan(image)["doc_pts"], gt_pts, image.shape)[0]

    # 원래 성공하는 사진만 사용
    samples = {}
    for name, gt_pts in ground_truth.items():
        if name.startswith("cond") and gt_pts is not None:
            image = imread_unicode(test_dir / name)
            if is_success(image, gt_pts):
                samples[name] = (image, gt_pts)
    print(f"실험에 쓰는 사진: {len(samples)}장\n")

    def edge_center(pts):
        return np.mean([pts[1], pts[2]], axis=0)  # 종이 오른쪽 변의 가운데

    experiments = []
    for soft_name, softness in [("또렷한 경계", 0.0), ("번진 경계", 0.15)]:
        for darkness in [0.3, 0.5, 0.7, 0.85]:
            experiments.append(
                (f"그림자, {soft_name}, 밝기 {darkness:.0%} 감소",
                 lambda im, g, d=darkness, s=softness: add_shadow(im, g, d, s))
            )
    for place, get_center in [("종이 안쪽", lambda g: np.mean(g, axis=0)), ("종이 테두리", edge_center)]:
        for radius in [0.05, 0.1, 0.15]:
            experiments.append(
                (f"빛 반사, {place}, 반지름 {radius:.0%}",
                 lambda im, g, c=get_center, r=radius: add_glare(im, c(g), r))
            )

    for title, effect in experiments:
        failed = [n[:-4] for n, (im, g) in samples.items() if not is_success(effect(im, g), g)]
        print(f"{title:32s} -> 성공 {len(samples) - len(failed)}/{len(samples)}  실패: {', '.join(failed) or '-'}")

    # 대표 사진의 원본, 그림자, 반사와 엣지를 한 장으로 저장
    name = "cond1_simple_1.jpg"
    image, gt_pts = samples[name]
    views = [
        ("Original", image),
        ("Shadow 85%", add_shadow(image, gt_pts, 0.85, 0.0)),
        ("Glare inside", add_glare(image, np.mean(gt_pts, axis=0), 0.15)),
        ("Glare on edge", add_glare(image, edge_center(gt_pts), 0.15)),
    ]
    columns = []
    for title, view in views:
        result = scanner.scan(view)
        tiles = [result["contour_drawn"], cv2.cvtColor(result["edges"], cv2.COLOR_GRAY2BGR), cv2.cvtColor(result["scanned"], cv2.COLOR_GRAY2BGR)]
        tiles = [cv2.copyMakeBorder(cv2.resize(t, (330, 440), interpolation=cv2.INTER_AREA), 0, 10, 5, 5, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        label = np.full((36, 340, 3), 255, dtype=np.uint8)
        cv2.putText(label, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2)
        columns.append(np.vstack([label] + tiles))
    save_dir = PROJECT_ROOT / "eda"
    os.makedirs(save_dir, exist_ok=True)
    imwrite_unicode(str(save_dir / "5_shadow_glare.jpg"), np.hstack(columns))
    print(f"\n비교 이미지 저장 완료: {save_dir / '5_shadow_glare.jpg'}")


if __name__ == "__main__":
    main()
