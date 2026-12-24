# A3-1: 휴대폰으로 찍은 종이를 똑바르게 펴서 스캔하게 만들기

> **OpenCV를 활용한 엣지 검출, 윤곽선 추출, 원근 투영 변환(Perspective Transform) 및 적응형 이진화 기반 대화형 문서 스캐너 애플리케이션입니다.**

---

## 1. 프로젝트 개요

스마트폰 카메라로 비스듬하게 촬영된 문서, 영수증, 명함 등의 사각형 영역을 자동으로 인식하고, 원근 왜곡을 수학적으로 보정한 후 평판 스캐너로 읽은 듯한 선명한 흑백 스캔본을 생성하는 비전 시스템입니다.

- **학습 시간**: 60시간
- **주요 기술**: Python, OpenCV (`cv2`), NumPy, Canny Edge, Homography Perspective Transform, Adaptive Thresholding
- **구현 특징**:
  - 수학적 4개 꼭짓점 정렬 알고리즘 (좌상/우상/우하/좌하)
  - 실시간 파라미터 튜닝을 위한 대화형 OpenCV 트랙바 GUI와 단계별 창 5개
  - 실시간 웹캠 스트림 스캔 모드 지원
  - 20장 벤치마크 테스트셋 및 규칙 기반 CV 한계 분석 보고서 수록

---

## 2. 디렉터리 구조

```text
A3-1/
├── src/
│   ├── scanner.py               # 전처리, Canny, 윤곽선, 투시 변환, 이진화 스캔 엔진
│   ├── gui.py                   # 트랙바 조절, 단계별 창 시각화, 웹캠 모드
│   ├── evaluate_scanner.py      # 정답 꼭짓점과 비교하는 20장 정량 평가
│   ├── eda.py                   # 밝기 히스토그램 분석
│   ├── condition_test.py        # 그림자와 빛 반사의 영향 실험
│   └── generate_test_samples.py # 합성 이미지 생성 (평가에는 사용하지 않음)
├── test_images/                 # LMS 표준 테스트 이미지 20장
│   ├── cond1_simple_1~5.jpg     # 단순 배경 + 정면
│   ├── cond2_shadow_1~5.jpg     # 그림자
│   ├── cond3_tilted_1~5.jpg     # 기울어짐
│   ├── cond4_complex_1~5.jpg    # 복잡한 배경
│   ├── ground_truth.json        # 사진별 정답 꼭짓점
│   └── image_info.csv           # 원본 파일명과 촬영 조건
├── test_images_synthetic/       # 초기에 만든 합성 이미지 (보관용)
├── eda/                         # 분석 그래프와 실패 사례 이미지
├── A3-1학습용.md                # 개념 정리
├── REPORT.md                    # 분석 보고서
└── README.md
```

---

## 3. 핵심 알고리즘 파이프라인

```
[입력 이미지]
      │
      ▼
1. Grayscale & Gaussian Blur (노이즈 평활화)
      │
      ▼
2. Canny Edge Detection & Morphology Close (경계선 검출, 끊어진 선 연결)
      │
      ▼
3. findContours & convexHull & approxPolyDP (면적 15% 이상, 꼭짓점 4개인 가장 큰 도형 선택)
      │
      ▼
4. 4-Corner Ordering (중심각 정렬 후 윗변 찾기: TL, TR, BR, BL 정렬)
      │
      ▼
5. getPerspectiveTransform & warpPerspective (호모그래피 평면 보정)
      │
      ▼
6. Adaptive Thresholding (조명 얼룩 제거 및 흑백 글씨 선명화)
```

---

## 4. 실행 방법

### 0) 설치
```bash
pip install opencv-python numpy matplotlib
```

### 1) 20장 정량 평가
검출한 꼭짓점을 정답과 비교해 성공률 표를 출력하고, 결과 이미지를 `output/`에 저장합니다.
```bash
python src/evaluate_scanner.py
```

### 2) 밝기 히스토그램 분석
그래프 3장을 `eda/`에 저장합니다.
```bash
python src/eda.py
```

### 3) 그림자와 빛 반사 실험
성공하는 사진에 그림자와 반사를 합성해 검출 결과가 어떻게 바뀌는지 출력합니다.
```bash
python src/condition_test.py
```

### 4) 대화형 트랙바 GUI 실행 (이미지 모드)
슬라이더를 실시간으로 조절하며 블러 크기, Canny 임계값, 적응형 이진화 블록 크기를 튜닝할 수 있습니다.
```bash
python src/gui.py --image test_images/cond1_simple_1.jpg
```
- 창이 너무 크거나 작으면 `--view-width 400`처럼 단계별 창의 가로 크기를 바꿀 수 있습니다.
- **단축키**:
  - `S`: 현재 보정된 고해상도 스캔본 저장 (`output/scan_result_*.png`)
  - `R`: 트랙바 파라미터 초기화
  - `Q` 또는 `ESC`: 프로그램 종료

### 5) 실시간 웹캠 스캐너 실행
웹캠에 문서를 비추면 프레임마다 문서를 찾아 초록색 윤곽선을 표시하며, `S` 키 입력 시 즉시 캡처하여 스캔본을 저장합니다.
```bash
python src/gui.py --webcam
```

---

## 5. 20장 테스트 결과 요약

| 조건 | 테스트 수 | 성공 | 실패 | 성공률 |
| :--- | :---: | :---: | :---: | :---: |
| 단순 배경 + 정면 | 5 | 4 | 1 | 80% |
| 그림자 있음 | 5 | 1 | 4 | 20% |
| 45도 이상 기울어짐 | 5 | 2 | 3 | 40% |
| 복잡한 배경 | 5 | 1 | 4 | 20% |
| **전체** | **20** | **8** | **12** | **40%** |

규칙을 개선하기 전에는 5장(25%)이었습니다. 표준 세트에는 45도를 확실히 넘는 사진이 없어, 가장 많이 기울거나 회전된 5장을 넣었습니다. 실패 원인과 파라미터 실험은 [REPORT.md](REPORT.md)에 있습니다.

---

## 6. 결론
- 엣지 검출부터 투시 변환까지 규칙 기반 문서 스캐너를 구현하고 20장으로 성능을 측정했습니다.
- 블러와 Canny 값을 15가지 조합으로 바꿔도 8장을 넘지 못해, 모든 사진에 맞는 값은 찾지 못했습니다.
- 모서리 잘림, 배경 무늬, 구겨짐은 규칙 추가만으로 해결하기 어려웠고, 데이터로 학습하는 방식이 필요한 이유를 보고서에 정리했습니다.
