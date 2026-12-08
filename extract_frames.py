from pathlib import Path
import cv2

video_path = "vid.mp4"
output_dir = Path("extracted_frames")
output_dir.mkdir(exist_ok=True)

target_frames = 20

cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = max(1, total_frames // target_frames)

saved_count = 0
frame_idx = 0

while cap.isOpened() and saved_count < target_frames:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % step == 0:
        out_file = output_dir / f"frame_{saved_count + 1:02d}.jpg"
        cv2.imwrite(str(out_file), frame)
        saved_count += 1

    frame_idx += 1

cap.release()
print(f"Saved {saved_count} in folder: {output_dir.resolve()}")