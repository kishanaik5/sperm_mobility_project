import cv2
from detector import SpermDetector
from tracker import SpermTracker
from metrics import compute_metrics   # 🔥 UPDATED

VIDEO_PATH = r"/Users/apple/sperm_mobility_project/input/semen_testing_video.mp4"
MODEL_PATH = r"/Users/apple/sperm_mobility_project/models/weights/best.pt"

detector = SpermDetector(MODEL_PATH)
tracker = SpermTracker()

cap = cv2.VideoCapture(VIDEO_PATH)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

frame_count = 0
display_interval = 2  # Show every Nth frame to the screen

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Always run detection + tracking on EVERY frame so DeepSORT
    # never loses continuity. Skipping frames here causes IDs to
    # reset because DeepSORT's Kalman filter ages-out the track.
    detections = detector.detect(frame)
    tracked = tracker.update(detections, frame)

    # Only render & show every Nth frame to keep display fast.
    if frame_count % display_interval == 0:
        for tid, (l, t, r, b) in tracked:
            cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
            cv2.putText(frame, f"ID:{tid}", (l, t-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow("Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# ──────────────────── ANALYSIS REPORT ────────────────────
track_history = tracker.track_history

metrics = compute_metrics(track_history, frame_width=frame_width)

print("\n" + "="*50)
print("       SPERM ANALYSIS REPORT")
print("="*50)
print(f"  Total Sperm Concentration : {metrics['count']} cells")
print(f"  Forward Progressive       : {metrics['progressive']} cells  ({metrics['progressive_pct']}%)")
print(f"  Non-Progressive (wigglers): {metrics['non_progressive']} cells  ({metrics['non_progressive_pct']}%)")
print(f"  Dead / Immotile           : {metrics['dead']} cells  ({metrics['dead_pct']}%)")
print("-"*50)
print(f"  Sperm Quality Score       : {metrics['quality_score']} / 100")
print("="*50 + "\n")