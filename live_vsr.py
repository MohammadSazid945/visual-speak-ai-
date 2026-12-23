"""Webcam se record karo -> Auto-AVSR (LRS3 English) se lip-read karo.
Isse repo ke root folder me rakho (infer.py ke saath) aur wahin se chalao:
    python live_vsr.py
SPACE = record, Q = quit
"""
import os, time
import cv2
import torch
from pipelines.pipeline import InferencePipeline

CONFIG = "configs/LRS3_V_WER19.1.ini"
SECONDS = 4
FPS = 25                      # model 25 fps maanta hai
OUT = "webcam_clip.mp4"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Device:", device, "| model load ho raha hai...")
pipe = InferencePipeline(CONFIG, device=device, detector="mediapipe", face_track=True)
print("Ready.")

cap = cv2.VideoCapture(0)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
result, recording, writer, t0, frames_written = "", False, None, 0, 0
status = "SPACE = record 4 sec | Q = quit"

while True:
    ok, frame = cap.read()
    if not ok:
        break
    raw = frame.copy()
    frame = cv2.flip(frame, 1)

    if recording:
        # time ke hisaab se frames likho taaki clip exactly 25 fps jaisi rahe
        target = int((time.time() - t0) * FPS)
        while frames_written <= target and frames_written < SECONDS * FPS:
            writer.write(raw); frames_written += 1
        left = SECONDS - (time.time() - t0)
        cv2.putText(frame, f"REC {max(left,0):.1f}s - bolo!", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if frames_written >= SECONDS * FPS:
            writer.release(); recording = False
            cv2.putText(frame, "Processing...", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow("VSR Live", frame); cv2.waitKey(1)
            try:
                result = pipe(os.path.abspath(OUT))
            except Exception as e:
                result = f"(error: {e})"
            print("hyp:", result)
    else:
        cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, "Prediction: " + result[:60], (20, H - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imshow("VSR Live", frame)

    k = cv2.waitKey(1) & 0xFF
    if k == ord(' ') and not recording:
        writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        recording, t0, frames_written = True, time.time(), 0
    elif k == ord('q'):
        break

cap.release(); cv2.destroyAllWindows()
