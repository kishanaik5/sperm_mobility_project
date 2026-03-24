import math

# ── WHO-inspired thresholds (normalised to frame_width) ────────────────────
MIN_NET_DIST_RATIO  = 0.05   # must travel 5% of frame width to be "active"
MAX_DEAD_DIST_RATIO = 0.01   # <1% from start = dead / immotile
MIN_STRAIGHTNESS    = 0.60   # net displacement / total path ≥ 60 % = progressive


def _center(box):
    l, t, r, b = box
    return (l + r) / 2, (t + b) / 2


def compute_metrics(track_history: dict, frame_width: int = 416) -> dict:
    """
    Classifies every tracked sperm as progressive / non-progressive / dead
    and returns a 0-100 quality score.

    Only evaluates tracks observed for ≥ 10 frames (ignores flickering detections).

    Args:
        track_history: {track_id: [(l,t,r,b), ...]} built by SpermTracker
        frame_width:   pixel width of the original frame (for normalisation)

    Returns dict keys:
        count, progressive, progressive_pct,
        non_progressive, non_progressive_pct,
        dead, dead_pct, quality_score
    """
    valid = {tid: boxes for tid, boxes in track_history.items() if len(boxes) >= 10}

    progressive = dead = non_progressive = 0

    for boxes in valid.values():
        cx0, cy0 = _center(boxes[0])
        cxN, cyN = _center(boxes[-1])

        # Net straight-line displacement from first to last position
        net_dist = math.hypot(cxN - cx0, cyN - cy0)

        # Furthest point ever reached from the starting position
        max_dist = max(math.hypot(_center(b)[0] - cx0, _center(b)[1] - cy0) for b in boxes)

        # Total cumulative path length (sum of frame-to-frame distances)
        total_path = sum(
            math.hypot(
                _center(boxes[i])[0] - _center(boxes[i - 1])[0],
                _center(boxes[i])[1] - _center(boxes[i - 1])[1],
            )
            for i in range(1, len(boxes))
        )

        # Straightness index: 1.0 = perfect straight line, 0 = random wiggle
        straightness = (net_dist / total_path) if total_path > 0 else 0.0

        # ── Classification ────────────────────────────────────────────
        if max_dist < MAX_DEAD_DIST_RATIO * frame_width:
            dead += 1                         # never left its starting zone
        elif net_dist > MIN_NET_DIST_RATIO * frame_width and straightness >= MIN_STRAIGHTNESS:
            progressive += 1                  # moved far AND in a straight direction
        else:
            non_progressive += 1              # moved but not directionally

    total = len(valid)
    pct = lambda n: round(n / total * 100, 2) if total else 0.0

    prog_pct = pct(progressive)
    dead_pct = pct(dead)
    non_pct  = pct(non_progressive)

    # Quality score (0–100): WHO-criteria inspired weighting
    quality_score = round(
        max(0.0, min(100.0, prog_pct * 0.75 + non_pct * 0.15 - dead_pct * 0.20)), 1
    )

    return {
        "count":               total,
        "progressive":         progressive,
        "progressive_pct":     prog_pct,
        "non_progressive":     non_progressive,
        "non_progressive_pct": non_pct,
        "dead":                dead,
        "dead_pct":            dead_pct,
        "quality_score":       quality_score,
    }
