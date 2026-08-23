# DeepFake Detection System

A beginner-friendly web application that analyzes uploaded **images** and
**videos** and predicts whether they are **REAL or FAKE**, entirely on your own
machine or server.

- Backend: **Python + Flask**
- AI: **PyTorch** running a pretrained **Vision Transformer deepfake classifier locally** (no external AI APIs)
- Computer vision: **OpenCV** (face detection + video frame sampling)
- Database: **SQLite** (detection history)
- Reports: **ReportLab** (downloadable PDF per detection)
- Frontend: HTML / CSS / vanilla JavaScript

> ⚠️ Educational project. AI detectors make mistakes — never treat a result as
> legal proof.

---

## Where does the pretrained model come from?

The app uses this real, publicly available Hugging Face model:

| | |
|---|---|
| **Model** | [`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection) |
| **Architecture** | `google/vit-base-patch16-224-in21k` Vision Transformer fine-tuned for binary REAL vs FAKE face classification |
| **Training data** | ~70k real and deepfake face images |
| **License** | Free to use; base ViT is Apache-2.0 — suitable for academic projects |
| **Size** | ≈ 350 MB fp32, runs comfortably on CPU (~1–3 s per image) |

**How downloading works:** on first use, `model.py` fetches the weights from the
Hugging Face Hub and converts them into one local file,
`models/pretrained_model.pth` (state dict + config + preprocessing params).
Every later start loads 100% from that local file — no internet needed.
You can also pre-download manually (recommended before deploying):

```bash
python download_model.py
```

Want to try a different detector? Any Hugging Face image-classification model
works via:

```bash
set DEEPFAKE_MODEL_ID=<huggingface/model-id>   # Windows
export DEEPFAKE_MODEL_ID=<huggingface/model-id> # Linux/macOS
```

---

## Project structure

```
deepfake/
├── app.py                 # Flask routes, upload validation & security
├── model.py               # Pretrained ViT loader + inference
├── detector.py            # Face detection, image/video pipelines
├── database.py            # SQLite history (database.py schema in file)
├── pdf_generator.py       # ReportLab PDF reports
├── download_model.py      # One-time model downloader
├── requirements.txt
├── Procfile               # Gunicorn start command (Render/Heroku)
├── render.yaml            # Render blueprint
├── .gitignore
├── models/
│   └── pretrained_model.pth   # created after first download
├── uploads/                   # temporary storage (files deleted after analysis)
├── templates/
│   ├── index.html         # Home + upload UI
│   ├── result.html        # Verdict page
│   └── history.html       # Dashboard + history
└── static/
    ├── style.css
    └── script.js
```

---

## 1–3. Installation, virtual environment & dependencies

Requires **Python 3.10+**.

```bash
cd path/to/deepfake

# create a virtual environment
python -m venv venv

# activate it
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Windows (cmd):
venv\Scripts\activate.bat
# macOS / Linux:
source venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Optional (saves disk space locally):** install the CPU-only build of
PyTorch *before* installing the rest:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 4. Downloading the pretrained model

Either let the app do it automatically on first run, or pre-download now:

```bash
python download_model.py
```

This creates `models/pretrained_model.pth` (~350 MB). It is git-ignored, so it
will not bloat your repository.

## 5. Running locally

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## 6. Testing with an image

1. On the home page keep the **Image** tab selected.
2. Upload a clear photo containing a front-facing face (JPG/PNG ≤ 10 MB).
3. Click **Detect DeepFake**.
4. You get a verdict (**REAL/FAKE**), confidence %, processing time, and a
   **Download Report** button.

Any normal photo works — real photos of people usually score REAL;
AI-generated or manipulated faces typically score FAKE.

## 7. Testing with a video

1. Switch to the **Video** tab.
2. Upload an MP4/MOV/AVI/MKV/WEBM clip (≤ 100 MB) showing a face.
3. Click **Detect DeepFake**.

The server samples up to **24 evenly-spaced frames**, detects the largest face
in each, classifies each face crop, and averages the probabilities into a final
verdict. The result page shows how many frames were sampled and analyzed.

Useful environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `DEEPFAKE_MAX_FRAMES` | `24` | Max frames sampled per video |
| `DEEPFAKE_THRESHOLD` | `0.5` | Fake-probability decision threshold |
| `DEEPFAKE_MODEL_ID` | see above | Swap in another HF classifier |
| `DEEPFAKE_MODEL_DIR` | `./models` | Where the `.pth` is stored |
| `DEEPFAKE_QUANTIZE` | `0` | `1` = int8 dynamic quantization (less RAM, slightly slower) |

## Security measures

- Extension whitelist (images/videos only) + per-type size limits +
  Flask `MAX_CONTENT_LENGTH`
- Content sniffing: images must decode with Pillow, videos with OpenCV
- `secure_filename` + random UUID storage names; files are never executed
- Uploaded files are deleted immediately after analysis
- SQLite is plain local state — no SQL injection surface (parameterized queries)

## 8. Deployment to Render

1. Push this folder to a GitHub repository.
2. On [render.com](https://render.com): **New → Blueprint** and select the repo
   (uses `render.yaml`), or create a **Web Service** manually with:

   - **Build command:**
     ```
     pip install --upgrade pip && pip install -r requirements.txt
     ```
   - **Start command:**
     ```
     gunicorn app:app --workers 1 --threads 4 --timeout 300
     ```

Notes:

- Keep **one worker** so the model loads once (RAM!).
- The model auto-downloads into the container on first request (~350 MB, adds
  ~30–60 s to the first cold boot). To avoid re-downloading on every deploy,
  attach a Render **persistent disk** and set `DEEPFAKE_MODEL_DIR` to a folder
  on that disk (see commented block in `render.yaml`).
- `gunicorn` does not run on Windows; test locally with `python app.py`.
  Render's Linux containers run gunicorn fine.

### CPU deployment limitations

- **Free tier (512 MB RAM)** is below the comfortable footprint of torch +
  ViT-base (~600 MB peak). Use the **Starter plan** (or enable
  `DEEPFAKE_QUANTIZE=1`, which reduces steady RAM but still peaks high while
  loading). [Hugging Face Spaces](https://huggingface.co/spaces) free CPU
  instances (16 GB) also run this app well if you add a small `Dockerfile`.
- Inference takes ~1–3 s per frame/image; a 24-frame video can take 30–60 s.
- Free-tier disks are ephemeral: history (`deepfake.db`) resets on redeploy.
  Attach a disk and point `DEEPFAKE_DB_PATH` at it to persist history.

## 9. Limitations & future improvements

Limitations:

- Single-face focus: only the largest detected face per frame is analyzed.
- Haar cascades miss profile/blurred/small faces → "UNKNOWN" results are honest
  failures, not errors.
- The public model was trained on limited data; accuracy drops on unusual
  lighting, heavy compression, screenshots of screens, or non-face media.
- CPU-only speed; no GPU acceleration.

Future improvements:

- MediaPipe face detection/mesh for more robust faces and multiple faces.
- XceptionNet / EfficientNet ensembles trained on FaceForensics++ & DFDC.
- Temporal (frame-sequence) models for videos instead of per-frame voting.
- Grad-CAM heatmaps showing which regions triggered "FAKE".
- User accounts and per-user history.
