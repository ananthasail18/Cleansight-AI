"""Self-contained ByteTrack implementation for anonymous person and vehicle tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.linalg
import scipy.optimize

from src.detection.detector import FrameDetections
from src.utils.config import TrackerConfig

try:
    import lap  # type: ignore[import-not-found]

    _HAS_LAP = hasattr(lap, "lapjv")
except Exception:
    lap = None
    _HAS_LAP = False

_GATING_PENALTY_COST = 10.0


class TrackState:
    """Lifecycle states of a tracked object."""

    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3


@dataclass(frozen=True)
class ActiveTrack:
    """Public anonymous track output emitted per frame."""

    track_id: int
    bbox_xyxy: np.ndarray
    confidence: float
    class_id: int
    class_name: str
    frame_number: int
    tracklet_len: int


def _xyxy_to_tlwh(xyxy: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [top_left_x, top_left_y, width, height]."""
    tlwh = np.asarray(xyxy, dtype=np.float32).copy()
    tlwh[2] = max(1e-3, tlwh[2] - tlwh[0])
    tlwh[3] = max(1e-3, tlwh[3] - tlwh[1])
    return tlwh


def _tlwh_to_xyah(tlwh: np.ndarray) -> np.ndarray:
    """Convert [top_left_x, top_left_y, width, height] to [cx, cy, aspect_ratio, height]."""
    ret = np.asarray(tlwh, dtype=np.float64).copy()
    ret[0] += ret[2] * 0.5
    ret[1] += ret[3] * 0.5
    height = max(ret[3], 1e-3)
    ret[2] = ret[2] / height
    ret[3] = height
    return ret


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)[:, None, :]  # (N, 1, 4)
    b = np.asarray(boxes_b, dtype=np.float32)[None, :, :]  # (1, M, 4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])

    union = area_a + area_b - inter_area
    return np.where(union > 1e-6, inter_area / union, 0.0).astype(np.float32)


def linear_assignment(
    cost_matrix: np.ndarray,
    thresh: float,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Solve optimal bipartite assignment with cost threshold gating."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty((0, 2), dtype=int), list(range(n_rows)), list(range(n_cols))

    if _HAS_LAP:
        _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=float(thresh))
        matches = np.asarray([[ix, int(mx)] for ix, mx in enumerate(x) if mx >= 0], dtype=int)
        if len(matches) == 0:
            matches = np.empty((0, 2), dtype=int)
        unmatched_a = np.where(x < 0)[0].tolist()
        unmatched_b = np.where(y < 0)[0].tolist()
        return matches, unmatched_a, unmatched_b

    row_ind, col_ind = scipy.optimize.linear_sum_assignment(cost_matrix)
    valid_pairs = [
        [int(r), int(c)]
        for r, c in zip(row_ind, col_ind)
        if cost_matrix[r, c] <= thresh
    ]
    matches = np.asarray(valid_pairs, dtype=int) if valid_pairs else np.empty((0, 2), dtype=int)
    matched_rows = set(matches[:, 0].tolist()) if len(matches) else set()
    matched_cols = set(matches[:, 1].tolist()) if len(matches) else set()
    unmatched_a = [i for i in range(n_rows) if i not in matched_rows]
    unmatched_b = [j for j in range(n_cols) if j not in matched_cols]
    return matches, unmatched_a, unmatched_b


class KalmanFilterXYAH:
    """Constant-velocity Kalman filter over bounding box state (cx, cy, a, h, vx, vy, va, vh)."""

    def __init__(self) -> None:
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim, dtype=np.float64)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim, dtype=np.float64)
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Initialize state mean and covariance from first (cx, cy, a, h) observation."""
        mean_pos = np.asarray(measurement, dtype=np.float64)
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = max(float(mean_pos[3]), 1.0)
        std = [
            2.0 * self._std_weight_position * h,
            2.0 * self._std_weight_position * h,
            1e-2,
            2.0 * self._std_weight_position * h,
            10.0 * self._std_weight_velocity * h,
            10.0 * self._std_weight_velocity * h,
            1e-5,
            10.0 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def multi_predict(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized prediction step across multiple tracks."""
        heights = np.maximum(mean[:, 3], 1.0)
        std_pos = [
            self._std_weight_position * heights,
            self._std_weight_position * heights,
            1e-2 * np.ones_like(heights),
            self._std_weight_position * heights,
        ]
        std_vel = [
            self._std_weight_velocity * heights,
            self._std_weight_velocity * heights,
            1e-5 * np.ones_like(heights),
            self._std_weight_velocity * heights,
        ]
        sqr = np.square(np.r_[std_pos, std_vel]).T
        motion_cov = np.asarray([np.diag(sqr[i]) for i in range(len(mean))], dtype=np.float64)

        next_mean = np.dot(mean, self._motion_mat.T)
        left = np.dot(self._motion_mat, covariance).transpose((1, 0, 2))
        next_cov = np.dot(left, self._motion_mat.T) + motion_cov
        return next_mean, next_cov

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project 8D state distribution to 4D measurement space."""
        h = max(float(mean[3]), 1.0)
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        innovation_cov = np.diag(np.square(std))
        proj_mean = np.dot(self._update_mat, mean)
        proj_cov = np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
        return proj_mean, proj_cov + innovation_cov

    def update(
        self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Correct predicted state with matched measurement (cx, cy, a, h)."""
        proj_mean, proj_cov = self.project(mean, covariance)
        chol_factor, lower = scipy.linalg.cho_factor(proj_cov, lower=True, check_finite=False)
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            np.dot(covariance, self._update_mat.T).T,
            check_finite=False,
        ).T
        innovation = measurement - proj_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_cov = covariance - np.linalg.multi_dot((kalman_gain, proj_cov, kalman_gain.T))
        return new_mean, new_cov


class STrack:
    """Single object tracklet managed by ByteTracker."""

    def __init__(
        self,
        xyxy: np.ndarray,
        score: float,
        class_id: int,
        class_name: str,
    ) -> None:
        self._tlwh = _xyxy_to_tlwh(xyxy)
        self.score = float(score)
        self.class_id = int(class_id)
        self.class_name = str(class_name)

        self.kalman_filter: KalmanFilterXYAH | None = None
        self.mean: np.ndarray | None = None
        self.covariance: np.ndarray | None = None

        self.track_id: int = 0
        self.is_activated: bool = False
        self.state: int = TrackState.New
        self.tracklet_len: int = 0
        self.frame_id: int = 0
        self.start_frame: int = 0

    @property
    def end_frame(self) -> int:
        return self.frame_id

    @property
    def tlwh(self) -> np.ndarray:
        """Current bounding box in [x, y, w, h] format."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] * 0.5
        return ret.astype(np.float32)

    @property
    def xyxy(self) -> np.ndarray:
        """Current bounding box in [x1, y1, x2, y2] format."""
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret.astype(np.float32)

    def mark_lost(self) -> None:
        self.state = TrackState.Lost

    def mark_removed(self) -> None:
        self.state = TrackState.Removed

    def activate(
        self,
        kalman_filter: KalmanFilterXYAH,
        frame_id: int,
        next_id_fn: Callable[[], int],
    ) -> None:
        """Activate a new tracklet and assign an instance-scoped temporary ID."""
        self.kalman_filter = kalman_filter
        self.track_id = next_id_fn()
        self.mean, self.covariance = self.kalman_filter.initiate(_tlwh_to_xyah(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track: STrack, frame_id: int) -> None:
        """Reactivate a previously occluded/lost track without changing its anonymous ID."""
        assert self.kalman_filter is not None and self.mean is not None and self.covariance is not None
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean,
            self.covariance,
            _tlwh_to_xyah(new_track.tlwh),
        )
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.score = new_track.score
        self.class_id = new_track.class_id
        self.class_name = new_track.class_name

    def update(self, new_track: STrack, frame_id: int) -> None:
        """Update an active tracklet with a matched detection."""
        assert self.kalman_filter is not None and self.mean is not None and self.covariance is not None
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean,
            self.covariance,
            _tlwh_to_xyah(new_track.tlwh),
        )
        self.state = TrackState.Tracked
        self.is_activated = True
        self.score = new_track.score
        self.class_id = new_track.class_id
        self.class_name = new_track.class_name


class ByteTracker:
    """Two-stage ByteTrack MOT tracker with per-session anonymous IDs and class gating."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        frame_rate: float = 30.0,
    ) -> None:
        self.config = config or TrackerConfig()
        self.config.validate()
        self.frame_rate = float(frame_rate)
        self.max_time_lost = max(1, int(round(self.frame_rate / 30.0 * self.config.track_buffer)))

        self.tracked_stracks: list[STrack] = []
        self.lost_stracks: list[STrack] = []
        self.removed_stracks: list[STrack] = []
        self.frame_id: int = 0
        self._id_counter: int = 0
        self.kalman_filter = KalmanFilterXYAH()

    def _next_id(self) -> int:
        self._id_counter += 1
        return self._id_counter

    def reset(self, frame_rate: float | None = None) -> None:
        """Reset tracker state and anonymous ID counter (called between videos)."""
        if frame_rate is not None:
            self.frame_rate = float(frame_rate)
            self.max_time_lost = max(1, int(round(self.frame_rate / 30.0 * self.config.track_buffer)))
        self.tracked_stracks = []
        self.lost_stracks = []
        self.removed_stracks = []
        self.frame_id = 0
        self._id_counter = 0
        self.kalman_filter = KalmanFilterXYAH()

    def _build_stracks(self, detections: FrameDetections, indices: np.ndarray) -> list[STrack]:
        """Convert selected detection indices into uninitialized STrack candidates."""
        stracks: list[STrack] = []
        for idx in indices:
            box = detections.xyxy[idx]
            area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
            if area < self.config.min_box_area:
                continue
            stracks.append(
                STrack(
                    xyxy=box,
                    score=float(detections.confidences[idx]),
                    class_id=int(detections.class_ids[idx]),
                    class_name=detections.class_names[idx],
                )
            )
        return stracks

    def _compute_cost_matrix(
        self,
        tracks: list[STrack],
        detections: list[STrack],
        fuse_score: bool = False,
    ) -> np.ndarray:
        """Compute IoU distance matrix with optional score fusion and class gating."""
        if not tracks or not detections:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)

        track_boxes = np.asarray([t.xyxy for t in tracks], dtype=np.float32)
        det_boxes = np.asarray([d.xyxy for d in detections], dtype=np.float32)
        ious = iou_matrix(track_boxes, det_boxes)

        if fuse_score:
            det_scores = np.asarray([d.score for d in detections], dtype=np.float32)[None, :]
            costs = 1.0 - (ious * det_scores)
        else:
            costs = 1.0 - ious

        if self.config.class_aware:
            track_cls = np.asarray([t.class_id for t in tracks], dtype=np.int32)[:, None]
            det_cls = np.asarray([d.class_id for d in detections], dtype=np.int32)[None, :]
            costs = np.where(track_cls == det_cls, costs, _GATING_PENALTY_COST)

        return costs.astype(np.float32)

    def _multi_predict(self, stracks: list[STrack]) -> None:
        """Predict next frame bounding boxes for all active and lost tracks."""
        if not stracks:
            return
        multi_mean = np.asarray([st.mean.copy() for st in stracks], dtype=np.float64)
        multi_cov = np.asarray([st.covariance for st in stracks], dtype=np.float64)
        for i, st in enumerate(stracks):
            if st.state != TrackState.Tracked:
                multi_mean[i, 7] = 0.0
        next_mean, next_cov = self.kalman_filter.multi_predict(multi_mean, multi_cov)
        for i, st in enumerate(stracks):
            st.mean = next_mean[i]
            st.covariance = next_cov[i]

    def update(
        self,
        detections: FrameDetections,
        frame_number: int | None = None,
    ) -> list[ActiveTrack]:
        """Run one ByteTrack association step and return active anonymous tracks."""
        self.frame_id += 1
        out_frame_number = self.frame_id - 1 if frame_number is None else int(frame_number)

        activated_stracks: list[STrack] = []
        refind_stracks: list[STrack] = []
        lost_stracks: list[STrack] = []
        removed_stracks: list[STrack] = []

        if len(detections) > 0:
            scores = detections.confidences
            high_mask = scores >= self.config.track_high_thresh
            low_mask = (scores >= self.config.track_low_thresh) & (
                scores < self.config.track_high_thresh
            )
            dets_high = self._build_stracks(detections, np.flatnonzero(high_mask))
            dets_low = self._build_stracks(detections, np.flatnonzero(low_mask))
        else:
            dets_high = []
            dets_low = []

        unconfirmed: list[STrack] = []
        tracked_stracks: list[STrack] = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        # Stage 1: Associate tracked + lost pool with high-confidence detections.
        strack_pool = self._joint_stracks(tracked_stracks, self.lost_stracks)
        self._multi_predict(strack_pool)

        dists = self._compute_cost_matrix(strack_pool, dets_high, fuse_score=self.config.fuse_score)
        matches, u_track, u_detection = linear_assignment(dists, thresh=self.config.match_thresh)

        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = dets_high[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind_stracks.append(track)

        # Stage 2: Associate remaining tracked targets with low-confidence detections (occlusion recovery).
        r_tracked_stracks = [
            strack_pool[i] for i in u_track if strack_pool[i].state == TrackState.Tracked
        ]
        dists_second = self._compute_cost_matrix(r_tracked_stracks, dets_low, fuse_score=False)
        matches_second, u_track_second, _ = linear_assignment(
            dists_second, thresh=self.config.second_match_thresh
        )

        for itracked, idet in matches_second:
            track = r_tracked_stracks[itracked]
            det = dets_low[idet]
            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind_stracks.append(track)

        for it in u_track_second:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        # Stage 3: Confirm or prune single-frame unconfirmed tracks against remaining high-conf boxes.
        remaining_dets_high = [dets_high[i] for i in u_detection]
        dists_unconfirmed = self._compute_cost_matrix(
            unconfirmed, remaining_dets_high, fuse_score=self.config.fuse_score
        )
        matches_unc, u_unconfirmed, u_det_unc = linear_assignment(
            dists_unconfirmed, thresh=self.config.unconfirmed_match_thresh
        )
        for itracked, idet in matches_unc:
            unconfirmed[itracked].update(remaining_dets_high[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        # Stage 4: Initialize new candidate tracks from remaining high-confidence detections.
        for inew in u_det_unc:
            det = remaining_dets_high[inew]
            if det.score < self.config.new_track_thresh:
                continue
            det.activate(self.kalman_filter, self.frame_id, self._next_id)
            activated_stracks.append(det)

        # Stage 5: Expire tracks lost beyond max_time_lost and clean duplicates.
        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = self._joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = self._joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = self._sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = self._sub_stracks(self.lost_stracks, self.removed_stracks)
        self.tracked_stracks, self.lost_stracks = self._remove_duplicate_stracks(
            self.tracked_stracks, self.lost_stracks
        )
        self.removed_stracks.extend(removed_stracks)
        if len(self.removed_stracks) > 1000:
            self.removed_stracks = self.removed_stracks[-1000:]

        active = [
            ActiveTrack(
                track_id=t.track_id,
                bbox_xyxy=t.xyxy,
                confidence=t.score,
                class_id=t.class_id,
                class_name=t.class_name,
                frame_number=out_frame_number,
                tracklet_len=t.tracklet_len,
            )
            for t in self.tracked_stracks
            if t.is_activated
        ]
        active.sort(key=lambda item: item.track_id)
        return active

    @staticmethod
    def _joint_stracks(tlista: list[STrack], tlistb: list[STrack]) -> list[STrack]:
        seen: set[int] = set()
        merged: list[STrack] = []
        for track in tlista:
            seen.add(track.track_id)
            merged.append(track)
        for track in tlistb:
            if track.track_id not in seen:
                seen.add(track.track_id)
                merged.append(track)
        return merged

    @staticmethod
    def _sub_stracks(tlista: list[STrack], tlistb: list[STrack]) -> list[STrack]:
        ids_b = {t.track_id for t in tlistb}
        return [t for t in tlista if t.track_id not in ids_b]

    def _remove_duplicate_stracks(
        self, stracksa: list[STrack], stracksb: list[STrack]
    ) -> tuple[list[STrack], list[STrack]]:
        if not stracksa or not stracksb:
            return stracksa, stracksb
        dists = self._compute_cost_matrix(stracksa, stracksb, fuse_score=False)
        pairs = np.where(dists < 0.15)
        dupa: set[int] = set()
        dupb: set[int] = set()
        for p, q in zip(*pairs):
            age_p = stracksa[p].frame_id - stracksa[p].start_frame
            age_q = stracksb[q].frame_id - stracksb[q].start_frame
            if age_p > age_q:
                dupb.add(int(q))
            else:
                dupa.add(int(p))
        resa = [t for i, t in enumerate(stracksa) if i not in dupa]
        resb = [t for i, t in enumerate(stracksb) if i not in dupb]
        return resa, resb
