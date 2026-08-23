"""
download_model.py
-----------------
Pre-downloads the pretrained deepfake model into models/pretrained_model.pth.

Run once before starting the app (optional - the app also downloads it
automatically on first use):

    python download_model.py

Weights source: https://huggingface.co/dima806/deepfake_vs_real_image_detection
"""

from model import ensure_model_downloaded

if __name__ == "__main__":
    print("Downloading pretrained deepfake model (one-time, ~350 MB)...")
    path = ensure_model_downloaded()
    print(f"\nDone. Model saved at: {path}")
    print("You can now run: python app.py")
