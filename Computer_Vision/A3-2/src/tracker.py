"""Motion Detection & Multi-Object Tracking Module"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    box: tuple  # (x, y, 너비, 높이)
    center: tuple
    area: float


@dataclass
class Track:
    id: int
    box: tuple
    center: tuple
    velocity: tuple = (0.0, 0.0)
    missing: int = 0
    path: list = field(default_factory=list)


class MotionDetector:
    """MOG2로 배경을 빼고 움직이는 덩어리의 박스와 중심점을 찾는다."""

    def __init__(self, learning_rate=0.002, min_area=800, var_threshold=25):
        self.learning_rate = learning_rate
        self.min_area = min_area
        self.subtractor = cv2.createBackgroundSubtractorMOG2(varThreshold=var_threshold, detectShadows=True)
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self.mask = None

    def detect(self, frame):
        raw = self.subtractor.apply(frame, learningRate=self.learning_rate)
        # 그림자는 127, 움직임은 255로 나오므로 그림자를 버린다.
        _, mask = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        self.mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)

        contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            detections.append(Detection((x, y, w, h), (x + w / 2, y + h / 2), area))
        return detections


class Tracker:
    """가까운 객체끼리 같은 ID로 잇고 이동 경로를 기억한다."""

    def __init__(self, max_distance=80, max_missing=20, use_velocity=False, use_size=False):
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.use_velocity = use_velocity
        self.use_size = use_size
        self.tracks = {}
        self.next_id = 1

    def update(self, detections):
        """새 검출 결과를 기존 객체와 연결하고 현재 객체 목록을 돌려준다."""
        pairs = self.match(detections)
        for track_id, index in pairs.items():
            self.move(self.tracks[track_id], detections[index])

        for track_id in list(self.tracks):
            if track_id in pairs:
                continue
            self.tracks[track_id].missing += 1
            if self.tracks[track_id].missing > self.max_missing:
                del self.tracks[track_id]

        for index in sorted(set(range(len(detections))) - set(pairs.values())):
            found = detections[index]
            self.tracks[self.next_id] = Track(self.next_id, found.box, found.center, path=[found.center])
            self.next_id += 1
        return list(self.tracks.values())

    def match(self, detections):
        """거리가 짧은 짝부터 하나씩 확정한다(Greedy)."""
        candidates = []
        for track in self.tracks.values():
            for index, found in enumerate(detections):
                distance = np.hypot(*np.subtract(self.expected_center(track), found.center))
                if distance <= self.max_distance:
                    candidates.append((distance + self.size_penalty(track, found), track.id, index))

        pairs = {}
        for _, track_id, index in sorted(candidates):
            if track_id not in pairs and index not in pairs.values():
                pairs[track_id] = index
        return pairs

    def expected_center(self, track):
        if not self.use_velocity:
            return track.center
        # 놓친 프레임 수만큼 같은 속도로 더 움직였다고 가정한다.
        steps = track.missing + 1
        return track.center[0] + track.velocity[0] * steps, track.center[1] + track.velocity[1] * steps

    def size_penalty(self, track, found):
        """박스 넓이가 두 배 차이 날 때마다 max_distance만큼 멀다고 본다."""
        if not self.use_size:
            return 0.0
        ratio = (found.box[2] * found.box[3]) / (track.box[2] * track.box[3])
        return abs(np.log2(ratio)) * self.max_distance

    def move(self, track, found):
        steps = track.missing + 1
        step = np.subtract(found.center, track.center) / steps
        # 박스가 흔들려도 속도가 튀지 않게 이전 속도와 섞는다.
        track.velocity = tuple(0.8 * np.array(track.velocity) + 0.2 * step)
        track.box, track.center, track.missing = found.box, found.center, 0
        track.path.append(found.center)
