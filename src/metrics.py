import math

# ─────────────────────────────────────────────────────────────────
# Thresholds (all normalised to frame_width)
# ─────────────────────────────────────────────────────────────────
# A sperm must travel this far from its start to be "active" at all
MIN_NET_DIST_RATIO     = 0.05   # 5 % of frame width
# A completely dead sperm never ventures more than this
MAX_DEAD_DIST_RATIO    = 0.01   # 1 % of frame width
# Straightness index (net displacement / total path length)
# 1.0 = perfectly straight line, 0 = random wiggling
MIN_STRAIGHTNESS       = 0.60   # must be 60 %+ straight to count as progressive


def _center(box):
    l, t, r, b = box
    return (l + r) / 2, (t + b) / 2


def compute_metrics(track_history, frame_width=416):
    """
    Returns a dict with:
      count           – total unique sperm observed
      progressive     – count moving in a consistent straight-line direction
      progressive_pct – as % of total
      dead            – count with near-zero movement
      dead_pct        – as % of total
      non_progressive – count that moved but not directionally
      non_progressive_pct
      quality_score   – 0-100 composite quality score
    """
    # Only evaluate tracks that were seen for ≥ 10 frames
    valid_tracks = {
        tid: boxes for tid, boxes in track_history.items()
        if len(boxes) >= 10
    }

    progressive     = 0
    dead            = 0
    non_progressive = 0

    for boxes in valid_tracks.values():
        cx_start, cy_start = _center(boxes[0])
        cx_end,   cy_end   = _center(boxes[-1])

        # 1. Net straight-line displacement (start → end)
        net_dist = math.sqrt((cx_end - cx_start) ** 2 +
                             (cy_end - cy_start) ** 2)

        # 2. Max displacement ever reached from the start point
        max_dist = 0.0
        for box in boxes:
            cx, cy = _center(box)
            d = math.sqrt((cx - cx_start) ** 2 + (cy - cy_start) ** 2)
            if d > max_dist:
                max_dist = d

        # 3. Total path length (sum of step-to-step distances)
        total_path = 0.0
        for i in range(1, len(boxes)):
            cx_a, cy_a = _center(boxes[i - 1])
            cx_b, cy_b = _center(boxes[i])
            total_path += math.sqrt((cx_b - cx_a) ** 2 + (cy_b - cy_a) ** 2)

        # 4. Straightness index = net / path  (1 = perfect line)
        straightness = (net_dist / total_path) if total_path > 0 else 0.0

        # ── Classification ──────────────────────────────────────
        if max_dist < MAX_DEAD_DIST_RATIO * frame_width:
            # Never left its starting zone — completely immotile
            dead += 1

        elif (net_dist  > MIN_NET_DIST_RATIO * frame_width and
              straightness >= MIN_STRAIGHTNESS):
            # Moved far AND in a consistent forward direction
            progressive += 1

        else:
            # Moved but not in a straight direction (wigglers / circles)
            non_progressive += 1

    total = len(valid_tracks)

    prog_pct   = (progressive     / total * 100) if total else 0.0
    dead_pct   = (dead            / total * 100) if total else 0.0
    non_pct    = (non_progressive / total * 100) if total else 0.0

    # ── Quality Score (0–100) ────────────────────────────────────
    # Heavily weighted toward progressive motility (like WHO criteria)
    # Bonus if very few dead.  Penalty for high dead %.
    quality_score = (prog_pct * 0.75) + (non_pct * 0.15) - (dead_pct * 0.20)
    quality_score = max(0.0, min(100.0, quality_score))

    return {
        "count":               total,
        "progressive":         progressive,
        "progressive_pct":     round(prog_pct,  2),
        "non_progressive":     non_progressive,
        "non_progressive_pct": round(non_pct,   2),
        "dead":                dead,
        "dead_pct":            round(dead_pct,  2),
        "quality_score":       round(quality_score, 1),
    }