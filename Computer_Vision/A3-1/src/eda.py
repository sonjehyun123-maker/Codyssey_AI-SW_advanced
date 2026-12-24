"""Exploratory Data Analysis for A3-1 test images.

테스트 이미지 20장의 밝기 분포(히스토그램)를 분석합니다.
1. 사진별 히스토그램 20개
2. 쉬운 케이스(5장)와 어려운 케이스(15장)의 평균 히스토그램 비교
3. 사진을 어둡게 만들수록 종이 테두리 엣지가 사라지는 과정
"""

import json
import os
import sys
from pathlib import Path
import cv2
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from scanner import DocumentScanner, imread_unicode

CONDITIONS = [
    ("단순 배경 + 정면", "cond1_simple"),
    ("그림자 있음", "cond2_shadow"),
    ("기울어짐", "cond3_tilted"),
    ("복잡한 배경", "cond4_complex"),
]
DARK_LEVEL = 64  # 이 값보다 어두우면 '어두운 픽셀'로 센다

EASY_COLOR = "#257de0"
HARD_COLOR = "#f47230"
TEXT_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"


def setup_korean_font():
    """Windows, WSL, Mac, Linux 중 있는 한글 폰트를 찾아 적용."""
    candidates = [
        "C:/Windows/Fonts/malgun.ttf",
        "/mnt/c/Windows/Fonts/malgun.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def gray_histogram(gray: np.ndarray) -> np.ndarray:
    """밝기 0~255별 픽셀 비율(%)을 계산. 사진 크기가 달라도 비교할 수 있다."""
    counts = np.bincount(gray.ravel(), minlength=256)
    return counts / gray.size * 100


def border_coverage(edges: np.ndarray, gt_pts) -> float:
    """정답 종이 테두리 중 엣지가 검출된 비율(0~1)을 계산. 사진 밖 테두리는 제외."""
    h, w = edges.shape
    near_edges = cv2.dilate(edges, np.ones((13, 13), np.uint8))  # 약 6픽셀 오차 허용
    pts = np.array(gt_pts, dtype=np.float32)

    hits = []
    for i in range(4):
        start, end = pts[i], pts[(i + 1) % 4]
        for t in np.linspace(0, 1, 200):
            x, y = (start + (end - start) * t).astype(int)
            if 0 <= x < w and 0 <= y < h:
                hits.append(near_edges[y, x] > 0)
    return float(np.mean(hits)) if hits else 0.0


def style_axis(ax):
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_COLOR, length=0, labelsize=8)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 255)
    ax.set_xticks([0, 64, 128, 192, 255])


def plot_all_histograms(grays, save_path):
    """사진 20장의 히스토그램을 조건별 한 줄씩 그린다."""
    fig, axes = plt.subplots(4, 5, figsize=(15, 9.5), sharex=True, sharey=True)
    for row, (cond_name, prefix) in enumerate(CONDITIONS):
        color = EASY_COLOR if row == 0 else HARD_COLOR
        for col in range(5):
            ax = axes[row, col]
            gray = grays[f"{prefix}_{col + 1}.jpg"]
            # 8단계씩 묶어 울퉁불퉁함을 줄인다
            hist = gray_histogram(gray).reshape(32, 8).sum(axis=1)
            ax.bar(np.arange(32) * 8 + 4, hist, width=7, color=color)
            style_axis(ax)
            ax.set_title(f"{cond_name} {col + 1}  (평균 {gray.mean():.0f})", fontsize=10, loc="left")
    fig.suptitle("사진별 밝기 히스토그램  (파랑: 쉬운 케이스, 주황: 어려운 케이스)", fontsize=14, x=0.01, ha="left")
    for ax in axes[-1]:
        ax.set_xlabel("밝기 (0 = 검정, 255 = 흰색)", fontsize=9, color=TEXT_COLOR)
    for ax in axes[:, 0]:
        ax.set_ylabel("픽셀 비율 (%)", fontsize=9, color=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def plot_easy_vs_hard(grays, save_path):
    """쉬운 케이스와 어려운 케이스의 평균 히스토그램을 겹쳐 그린다."""
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(32) * 8 + 4
    for label, color, is_easy in [("쉬운 케이스 5장", EASY_COLOR, True), ("어려운 케이스 15장", HARD_COLOR, False)]:
        hists = [
            gray_histogram(g).reshape(32, 8).sum(axis=1)
            for name, g in grays.items()
            if name.startswith("cond1_simple") == is_easy
        ]
        ax.plot(x, np.mean(hists, axis=0), color=color, linewidth=2, label=label)
    style_axis(ax)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("밝기 (0 = 검정, 255 = 흰색)", color=TEXT_COLOR)
    ax.set_ylabel("픽셀 비율 (%)", color=TEXT_COLOR)
    ax.set_title("쉬운 사진은 밝은 쪽에 몰려 있고, 어려운 사진은 넓게 퍼져 있다", fontsize=13, loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def plot_dark_experiment(gray, gt_pts, save_path):
    """같은 사진을 점점 어둡게 만들며 히스토그램과 엣지의 변화를 그린다."""
    levels = [1.0, 0.35, 0.15]
    thresholds = [(60, 160), (20, 60)]
    fig, axes = plt.subplots(4, 3, figsize=(11, 15), gridspec_kw={"height_ratios": [1.35, 0.7, 1.35, 1.35]})

    for col, level in enumerate(levels):
        dark = cv2.convertScaleAbs(gray, alpha=level)
        axes[0, col].imshow(dark, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(f"밝기 {level:.0%}  (평균 {dark.mean():.0f})", fontsize=12)
        axes[0, col].axis("off")

        hist = gray_histogram(dark).reshape(32, 8).sum(axis=1)
        axes[1, col].bar(np.arange(32) * 8 + 4, hist, width=7, color=EASY_COLOR)
        style_axis(axes[1, col])
        axes[1, col].set_ylim(0, 60)
        axes[1, col].set_title(f"밝기 표준편차 {dark.std():.0f}", fontsize=10)

        for row, (low, high) in enumerate(thresholds, start=2):
            scanner = DocumentScanner(canny_low=low, canny_high=high)
            edges = scanner.detect_edges(scanner.preprocess(dark)[1])
            axes[row, col].imshow(edges, cmap="gray", vmin=0, vmax=255)
            axes[row, col].set_title(
                f"Canny {low}/{high}: 테두리 {border_coverage(edges, gt_pts):.0%} 검출", fontsize=10
            )
            axes[row, col].axis("off")

    fig.suptitle("같은 사진도 어두워지면 밝기 차이가 줄어 엣지가 사라진다", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(save_path, dpi=100)
    plt.close(fig)


def main():
    test_dir = PROJECT_ROOT / "test_images"
    save_dir = PROJECT_ROOT / "eda"
    os.makedirs(save_dir, exist_ok=True)
    setup_korean_font()

    with open(test_dir / "ground_truth.json", encoding="utf-8") as f:
        ground_truth = json.load(f)

    scanner = DocumentScanner()
    grays = {}
    print(f"{'파일명':22s} | 평균 밝기 | 표준편차 | 어두운 픽셀")
    print("-" * 62)
    for _, prefix in CONDITIONS:
        for i in range(1, 6):
            name = f"{prefix}_{i}.jpg"
            gray, _ = scanner.preprocess(imread_unicode(test_dir / name))
            grays[name] = gray
            dark_ratio = (gray < DARK_LEVEL).mean()
            print(f"{name:25s} | {gray.mean():8.0f}  | {gray.std():7.0f}  | {dark_ratio:9.0%}")

    print("-" * 62)
    for label, is_easy in [("쉬운 케이스 평균", True), ("어려운 케이스 평균", False)]:
        group = [g for n, g in grays.items() if n.startswith("cond1_simple") == is_easy]
        mean = np.mean([g.mean() for g in group])
        std = np.mean([g.std() for g in group])
        dark = np.mean([(g < DARK_LEVEL).mean() for g in group])
        print(f"{label}: 밝기 {mean:.0f}, 표준편차 {std:.0f}, 어두운 픽셀 {dark:.0%}")

    plot_all_histograms(grays, save_dir / "1_histogram_all.png")
    plot_easy_vs_hard(grays, save_dir / "2_easy_vs_hard.png")
    sample = "cond1_simple_1.jpg"
    plot_dark_experiment(grays[sample], ground_truth[sample], save_dir / "3_dark_experiment.png")
    print(f"\n그래프 3장 저장 완료: {save_dir}")


if __name__ == "__main__":
    main()
