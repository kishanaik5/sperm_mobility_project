from deep_sort_realtime.deepsort_tracker import DeepSort


class SpermTracker:
    """
    Wraps DeepSORT to maintain per-ID bounding-box history across all frames.
    track_history: {track_id: [(l, t, r, b), ...]}
    """

    def __init__(self):
        self.tracker = DeepSort(
            max_age=70,               # frames to keep a lost track alive
            n_init=3,                 # frames before confirming a new track
            max_cosine_distance=0.2,
            nn_budget=100,
        )
        self.track_history: dict[int, list] = {}

    def smooth_bbox(self, prev, curr, alpha: float = 0.7):
        """Exponential moving average to reduce bbox jitter."""
        return tuple(int(alpha * p + (1 - alpha) * n) for p, n in zip(prev, curr))

    def update(self, detections: list, frame) -> list:
        """
        Args:
            detections: output of SpermDetector.detect()
            frame:      the same BGR frame passed to the detector
        Returns:
            list of (track_id, (l, t, r, b)) for confirmed + recent unconfirmed tracks
        """
        h, w, _ = frame.shape
        clean = []
        for (x, y, bw, bh), conf, cls in detections:
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(w, int(x + bw)), min(h, int(y + bh))
            if x2 <= x1 or y2 <= y1:
                continue
            if frame[y1:y2, x1:x2].size == 0:
                continue
            clean.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))

        tracks = self.tracker.update_tracks(clean, frame=frame)
        results = []

        for track in tracks:
            if not track.is_confirmed() and track.time_since_update > 5:
                continue

            tid = track.track_id
            l, t, r, b = map(int, track.to_ltrb())
            l, t = max(0, l), max(0, t)
            r, b = min(w, r), min(h, b)
            if r <= l or b <= t:
                continue

            prev = self.track_history.get(tid, [])
            smoothed = self.smooth_bbox(prev[-1], (l, t, r, b)) if prev else (l, t, r, b)
            self.track_history.setdefault(tid, []).append(smoothed)
            results.append((tid, smoothed))

        return results
