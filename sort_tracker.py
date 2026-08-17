"""Simple SORT-style multi-object tracker (IoU + Kalman filter)."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(bb_test, bb_gt):
    """Intersection over Union between two boxes [x1, y1, x2, y2]."""
    xx1 = max(bb_test[0], bb_gt[0])
    yy1 = max(bb_test[1], bb_gt[1])
    xx2 = min(bb_test[2], bb_gt[2])
    yy2 = min(bb_test[3], bb_gt[3])
    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    inter = w * h
    area1 = (bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
    area2 = (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1])
    return inter / (area1 + area2 - inter + 1e-6)


class KalmanBoxTracker:
    """Single-object tracker with a basic constant-velocity Kalman filter."""

    count = 0

    def __init__(self, bbox, label="object"):
        # State: [cx, cy, s, r, vcx, vcy, vs]
        self.x = np.zeros((7, 1))
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        r = (bbox[2] - bbox[0]) / (bbox[3] - bbox[1] + 1e-6)
        self.x[:4] = np.array([[cx], [cy], [s], [r]])

        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1
        self.H = np.eye(4, 7)
        self.P = np.eye(7) * 10
        self.P[4:, 4:] *= 100
        self.Q = np.eye(7)
        self.Q[4:, 4:] *= 0.01
        self.R = np.eye(4) * 1

        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.label = label
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

    def predict(self):
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.get_state()

    def update(self, bbox, label=None):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        if label:
            self.label = label

        z = np.array([
            [(bbox[0] + bbox[2]) / 2],
            [(bbox[1] + bbox[3]) / 2],
            [(bbox[2] - bbox[0]) * (bbox[3] - bbox[1])],
            [(bbox[2] - bbox[0]) / (bbox[3] - bbox[1] + 1e-6)],
        ])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def get_state(self):
        cx, cy, s, r = self.x[0, 0], self.x[1, 0], max(self.x[2, 0], 1e-6), self.x[3, 0]
        w = np.sqrt(s * r)
        h = s / (w + 1e-6)
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


class Sort:
    """SORT multi-object tracker."""

    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        KalmanBoxTracker.count = 0

    def update(self, detections):
        """
        detections: list of [x1, y1, x2, y2, conf, label]
        returns: list of [x1, y1, x2, y2, track_id, label]
        """
        # Predict existing tracks
        for t in self.trackers:
            t.predict()

        trks = [t.get_state() for t in self.trackers]
        matched, unmatched_dets, unmatched_trks = self._associate(detections, trks)

        for m in matched:
            self.trackers[m[1]].update(detections[m[0]][:4], detections[m[0]][5])

        for i in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(detections[i][:4], detections[i][5]))

        results = []
        new_trackers = []
        for t in self.trackers:
            if t.time_since_update < 1 and (t.hit_streak >= self.min_hits or t.age <= self.min_hits):
                box = t.get_state()
                results.append([*box, t.id + 1, t.label])
            if t.time_since_update <= self.max_age:
                new_trackers.append(t)
        self.trackers = new_trackers
        return results

    def _associate(self, detections, trackers):
        if len(trackers) == 0:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(trackers)))

        iou_matrix = np.zeros((len(detections), len(trackers)))
        for d, det in enumerate(detections):
            for t, trk in enumerate(trackers):
                iou_matrix[d, t] = iou(det[:4], trk)

        row_idx, col_idx = linear_sum_assignment(-iou_matrix)
        matched, unmatched_dets, unmatched_trks = [], [], []

        for d in range(len(detections)):
            if d not in row_idx:
                unmatched_dets.append(d)
        for t in range(len(trackers)):
            if t not in col_idx:
                unmatched_trks.append(t)

        for r, c in zip(row_idx, col_idx):
            if iou_matrix[r, c] < self.iou_threshold:
                unmatched_dets.append(r)
                unmatched_trks.append(c)
            else:
                matched.append([r, c])

        return matched, unmatched_dets, unmatched_trks
