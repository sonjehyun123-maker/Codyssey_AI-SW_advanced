"""ORB/SIFT Feature Matching Target Recognition"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MatchResult:
    found: bool
    scene_points: int  # 화면에서 뽑은 특징점 수
    matched: int  # 비율 검사를 통과한 수
    inliers: int  # 물체 한 장의 움직임으로 설명되는 수
    corners: np.ndarray = None


class FeatureMatcher:
    """등록한 물체 사진 한 장을 화면에서 찾는다."""

    def __init__(self, target, method="orb", ratio=0.75, min_inliers=12):
        if method == "orb":
            self.extractor = cv2.ORB_create(nfeatures=1000)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        else:
            self.extractor = cv2.SIFT_create(nfeatures=1000)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.size = target.shape[1], target.shape[0]
        self.points, self.descriptors = self.extract(target)
        if len(self.points) < min_inliers:
            raise ValueError("등록한 사진에 특징점이 너무 적습니다. 무늬나 글자가 많은 물체를 쓰세요.")

    def extract(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return self.extractor.detectAndCompute(gray, None)

    def find(self, frame):
        points, descriptors = self.extract(frame)
        if descriptors is None or len(points) < 2:
            return MatchResult(False, len(points), 0, 0)

        # 1등과 2등 후보의 차이가 뚜렷한 짝만 믿는다(Lowe 비율 검사).
        good = [pair[0] for pair in self.matcher.knnMatch(self.descriptors, descriptors, k=2)
                if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance]
        if len(good) < 4:
            return MatchResult(False, len(points), len(good), 0)

        source = np.float32([self.points[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        scene = np.float32([points[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, keep = cv2.findHomography(source, scene, cv2.RANSAC, 5.0)
        if homography is None:
            return MatchResult(False, len(points), len(good), 0)

        inliers = int(keep.sum())
        w, h = self.size
        corners = cv2.perspectiveTransform(np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]]), homography)
        # 찌그러지거나 점처럼 작아진 사각형은 우연한 매칭으로 본다.
        plausible = cv2.isContourConvex(corners.astype(np.int32)) and cv2.contourArea(corners) > 400
        found = inliers >= self.min_inliers and plausible
        return MatchResult(found, len(points), len(good), inliers, corners if found else None)
