"""이미지 평균 계산 방식별 속도 비교 벤치마크.

4가지 방식:
1. 순수 파이썬 4중 루프
2. 사진별 루프 + NumPy
3. np.mean(axis=(1,2,3))
4. reshape(N,-1).mean(axis=1)

결과 일치 여부(allclose) 함께 검증합니다.
"""

import os
import sys
import time
import numpy as np

# __file__ 기준 경로로 data/ 위치를 찾음 (실행 위치와 무관)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_PATH = os.path.join(BASE, "data", "product_images.npy")

if not os.path.exists(IMG_PATH):
    raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {IMG_PATH}")

images = np.load(IMG_PATH)
n_images, h, w, c = images.shape

print(f"이미지 로드 완료: {n_images}장, {h}x{w}x{c} 형태")
print("-" * 80)

# 방법 1: 순수 파이썬 4중 루프
print("[1] 순수 파이썬 4중 루프")
t0 = time.perf_counter()
method1_means = np.zeros(n_images)
for i in range(n_images):
    total = 0.0
    for h_idx in range(h):
        for w_idx in range(w):
            for c_idx in range(c):
                total += images[i, h_idx, w_idx, c_idx]
    method1_means[i] = total / (h * w * c)
t1 = time.perf_counter() - t0
print(f"  실행 시간: {t1*1000:.2f} ms")

# 방법 2: 사진별 루프 + NumPy
print("[2] 사진별 루프 + NumPy (np.mean 각 사진)")
t0 = time.perf_counter()
method2_means = np.zeros(n_images)
for i in range(n_images):
    method2_means[i] = np.mean(images[i])
t2 = time.perf_counter() - t0
print(f"  실행 시간: {t2*1000:.2f} ms")

# 방법 3: np.mean(axis=(1,2,3))
print("[3] np.mean(axis=(1,2,3)) - 축 벡터 연산")
t0 = time.perf_counter()
method3_means = np.mean(images, axis=(1, 2, 3))
t3 = time.perf_counter() - t0
print(f"  실행 시간: {t3*1000:.2f} ms")

# 방법 4: reshape(N,-1).mean(axis=1)
print("[4] reshape(N,-1).mean(axis=1)")
t0 = time.perf_counter()
method4_means = images.reshape(n_images, -1).mean(axis=1)
t4 = time.perf_counter() - t0
print(f"  실행 시간: {t4*1000:.2f} ms")

print("-" * 80)
print("결과 일치 검증 (allclose):")
print(f"  1 vs 2: {np.allclose(method1_means, method2_means)}")
print(f"  1 vs 3: {np.allclose(method1_means, method3_means)}")
print(f"  1 vs 4: {np.allclose(method1_means, method4_means)}")
print(f"  2 vs 3: {np.allclose(method2_means, method3_means)}")
print(f"  2 vs 4: {np.allclose(method2_means, method4_means)}")
print(f"  3 vs 4: {np.allclose(method3_means, method4_means)}")

print("-" * 80)
print("속도 배수 (기준: 방법 1)")
print(f"  1 vs 2: {t1/t2:.1f}x")
print(f"  1 vs 3: {t1/t3:.1f}x")
print(f"  1 vs 4: {t1/t4:.1f}x")