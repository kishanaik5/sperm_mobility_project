from deep_sort_realtime.deepsort_tracker import DeepSort
import math

class SpermTracker:
    def __init__(self):
        self.tracker = DeepSort(
            max_age=70,
            n_init=3,
            max_cosine_distance=0.2,
            nn_budget=100
        )
        self.track_history = {}

    def smooth_bbox(self, prev, curr, alpha=0.7):
        return tuple(int(alpha*p + (1-alpha)*n) for p, n in zip(prev, curr))

    def update(self, detections, frame):
        h, w, _ = frame.shape

        # 🔥 PRE-FILTER BEFORE DEEPSORT
        clean_detections = []

        for det in detections:
            (x, y, bw, bh), conf, cls = det

            x1 = int(x)
            y1 = int(y)
            x2 = int(x + bw)
            y2 = int(y + bh)

            # Clamp
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            # Validate
            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]

            # 🚨 CRITICAL FIX
            if crop.size == 0:
                continue

            clean_detections.append(([x1, y1, x2-x1, y2-y1], conf, cls))

        tracks = self.tracker.update_tracks(clean_detections, frame=frame)

        results = []

        for track in tracks:
            if not track.is_confirmed():
                if track.time_since_update > 5:
                    continue

            tid = track.track_id
            l, t, r, b = map(int, track.to_ltrb())

            # Clamp
            l = max(0, l)
            t = max(0, t)
            r = min(w, r)
            b = min(h, b)

            if r <= l or b <= t:
                continue

            if tid in self.track_history:
                prev = self.track_history[tid][-1]
                smoothed = self.smooth_bbox(prev, (l,t,r,b))
            else:
                smoothed = (l,t,r,b)

            self.track_history.setdefault(tid, []).append(smoothed)

            results.append((tid, smoothed))

        return results