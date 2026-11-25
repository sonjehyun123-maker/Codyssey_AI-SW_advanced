"""이미지 1,500장의 '사진별 평균 밝기'를 4가지 방법으로 구하고 시간 비교."""

import os
import time
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # test의 상위 = A1-1
images = np.load(os.path.join(BASE, "data", "product_images.npy"))   # shape (1500, 64, 64, 3)
N = images.shape[0]


def timer(func):
    """함수를 실행하고 (결과, 걸린 시간 ms)를 돌려준다."""
    start = time.perf_counter()
    result = func()
    elapsed = (time.perf_counter() - start) * 1000
    return np.array(result), elapsed


# 방법 1: 순수 파이썬 4중 루프 (C++ 스타일)
def pure_python():
    data = images.tolist()          # NumPy 배열 → 파이썬 리스트
    means = []
    for img in data:                # 1,500번
        total = 0
        for row in img:             # 64번
            for pixel in row:       # 64번
                for value in pixel: # 3번
                    total += value
        means.append(total / (64 * 64 * 3))
    return means


# 방법 2: 사진별로만 파이썬 루프, 안쪽 계산은 NumPy
def loop_per_image():
    return [img.mean() for img in images]


# 방법 3: 미션 코드 방식 (axis로 한 번에)
def numpy_axis():
    return np.mean(images, axis=(1, 2, 3))


# 방법 4: 한 줄로 펼친 뒤 평균 (연속 메모리를 쭉 읽음)
def numpy_reshape():
    return images.reshape(N, -1).mean(axis=1)


methods = {
    "1. 순수 파이썬 4중 루프": pure_python,
    "2. 사진별 루프 + NumPy": loop_per_image,
    "3. np.mean(axis=(1,2,3))": numpy_axis,
    "4. reshape(N,-1).mean(axis=1)": numpy_reshape,
}

baseline = None
print(f"{'방법':<32}{'시간(ms)':>10}   결과 일치")
print("-" * 55)
for name, func in methods.items():
    result, ms = timer(func)
    if baseline is None:
        baseline = result
    same = np.allclose(result, baseline)
    print(f"{name:<32}{ms:>10.1f}   {same}")