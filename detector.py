"""
detector.py
-----------
Face detection + deepfake analysis pipeline (images and videos).

Face detection uses OpenCV's classic Haar Cascade frontal-face detector
(weights ship inside the opencv package itself - nothing extra to download).
Detected faces are cropped and passed to the pretrained ViT model in model.py.

Videos are analyzed by sampling a limited number of evenly-spaced frames
(not every frame) so CPU processing stays fast.
"""

import os
import time
from datetime import datetime, timezone

import cv2
import numpy as np
from PIL import Image

from model import get_model

CASCADE_PATH = os.path.join(
    cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
)

MAX_VIDEO_FRAMES = int(os.environ.get("DEEPFAKE_MAX_FRAMES", "24"))
FACE_MARGIN = 0.18
DETECTION_THRESHOLD = float(os.environ.get("DEEPFAKE_THRESHOLD", "0.5"))

_face_cascade = None


def _get_cascade():
    global _face_cascade
    if _face_cascade is None:
        cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if cascade.empty():
            raise RuntimeError(
                "Failed to load Haar cascade from OpenCV installation."
            )
        _face_cascade = cascade
    return _face_cascade


def detect_largest_face(bgr_image):
    """Return (x0, y0, x1, y1) of the largest face, or None."""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = _get_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    h_img, w_img = bgr_image.shape[:2]
    mx, my = int(w * FACE_MARGIN), int(h * FACE_MARGIN)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(w_img, x + w + mx), min(h_img, y + h + my)
    return int(x0), int(y0), int(x1), int(y1)


def _crop_to_pil(bgr_image, box):
    x0, y0, x1, y1 = box
    face_bgr = bgr_image[y0:y1, x0:x1]
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(face_rgb)


# ---------------------------------------------------------------------- #
# Image analysis                                                          #
# ---------------------------------------------------------------------- #
def analyze_image(image_path):
    t0 = time.time()

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Could not read the image file. It may be corrupt "
                         "or in an unsupported format.")

    box = detect_largest_face(image)
    faces_detected = 1 if box is not None else 0

    if box is not None:
        face_pil = _crop_to_pil(image, box)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        face_pil = Image.fromarray(rgb)

    model = get_model()
    label, confidence, prob_fake = model.predict(face_pil)

    return {
        "prediction": label,
        "confidence": confidence,
        "prob_fake": round(prob_fake * 100, 2),
        "prob_real": round((1.0 - prob_fake) * 100, 2),
        "faces_detected": faces_detected,
        "frames_sampled": 1,
        "frames_analyzed": 1 if box else 0,
        "duration_seconds": 0.0,
        "processing_time": round(time.time() - t0, 2),
        "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "note": "" if box else
                "No face found - classified using the full image instead.",
    }


# ---------------------------------------------------------------------- #
# Video analysis                                                          #
# ---------------------------------------------------------------------- #
def _sample_indices(total_frames):
    n = min(MAX_VIDEO_FRAMES, total_frames)
    if total_frames <= 0 or n <= 0:
        return []
    return np.linspace(0, total_frames - 1, num=n, dtype=int).tolist()


def _read_sequential_samples(cap, wanted):
    """Fallback when frame-count metadata is missing/unreliable."""
    samples, kept, idx = [], [], 0
    step = 10
    while len(samples) < wanted:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx % step == 0:
            samples.append(frame)
            kept.append(idx)
        idx += 1
    return samples, kept


def analyze_video(video_path):
    t0 = time.time()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file. It may be corrupt "
                         "or in an unsupported format.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    duration = round(total_frames / fps, 1) if fps > 0 and total_frames > 0 else 0.0

    model = get_model()
    fake_probs = []
    per_frame_labels = []
    frames_sampled = 0

    indices = _sample_indices(total_frames)
    if indices:
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frames_sampled += 1
            box = detect_largest_face(frame)
            if box is None:
                per_frame_labels.append(None)
                continue
            label, _conf, prob_fake = model.predict(_crop_to_pil(frame, box))
            fake_probs.append(prob_fake)
            per_frame_labels.append(label)
    else:
        frames, kept = _read_sequential_samples(cap, MAX_VIDEO_FRAMES)
        for frame in frames:
            frames_sampled += 1
            box = detect_largest_face(frame)
            if box is None:
                per_frame_labels.append(None)
                continue
            label, _conf, prob_fake = model.predict(_crop_to_pil(frame, box))
            fake_probs.append(prob_fake)
            per_frame_labels.append(label)

    cap.release()

    frames_with_faces = len(fake_probs)
    if frames_with_faces == 0:
        return {
            "prediction": "UNKNOWN",
            "confidence": 0.0,
            "prob_fake": 0.0,
            "prob_real": 0.0,
            "faces_detected": 0,
            "frames_sampled": frames_sampled,
            "frames_analyzed": 0,
            "duration_seconds": duration,
            "processing_time": round(time.time() - t0, 2),
            "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "note": "No faces were detected in any sampled frame, so no "
                    "verdict could be made. Try a clearer/close-up video.",
        }

    avg_fake = float(np.mean(fake_probs))
    label = "FAKE" if avg_fake >= DETECTION_THRESHOLD else "REAL"
    confidence = (avg_fake if label == "FAKE" else 1.0 - avg_fake) * 100.0
    agreeing = sum(
        1 for l in per_frame_labels if l == label
    )

    return {
        "prediction": label,
        "confidence": round(confidence, 2),
        "prob_fake": round(avg_fake * 100, 2),
        "prob_real": round((1.0 - avg_fake) * 100, 2),
        "faces_detected": frames_with_faces,
        "frames_sampled": frames_sampled,
        "frames_analyzed": frames_with_faces,
        "duration_seconds": duration,
        "processing_time": round(time.time() - t0, 2),
        "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "note": f"{agreeing} of {frames_with_faces} analyzed frames agree "
                f"with this verdict.",
    }
