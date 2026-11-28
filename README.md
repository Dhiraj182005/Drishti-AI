# Drishti AI

A hands-free AI assistant for blind and low-vision people. The phone camera streams live to a FastAPI backend, which warns about obstacles automatically and answers spoken questions like "What's in front of me?" or "Read this".

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan and build sections.

## Run locally (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
python -m ml.train_intent     # train the voice-intent classifier (optional, a few seconds)
uvicorn app.main:app --reload
```

Without the trained classifier, the app still works using keyword rules only.

Then open http://127.0.0.1:8000/docs and try `POST /debug/detect` with a photo.
The YOLO weights (`models/yolo11n.pt`) download automatically on first start.

## Try live mode on your phone

The camera only works on a **secure origin** (HTTPS or `localhost`). Pick one:

**A. USB cable (Android, easiest, no HTTPS needed)**
1. On the phone: enable Developer options → USB debugging, then connect the cable.
2. On the laptop, open `chrome://inspect/#devices` in Chrome → **Port forwarding** → add `8000` → `localhost:8000` → tick "Enable port forwarding".
3. Run `uvicorn app.main:app` on the laptop.
4. On the phone, open `http://localhost:8000` in Chrome and tap anywhere.

**B. Same Wi-Fi + Chrome flag**
1. Run `uvicorn app.main:app --host 0.0.0.0` (allow it through Windows Firewall).
2. Find the laptop's IP with `ipconfig` (e.g. `192.168.1.5`).
3. On the phone, open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, add `http://192.168.1.5:8000`, enable it, then relaunch Chrome.
4. Open `http://192.168.1.5:8000`.

**C. HTTPS tunnel:** `ngrok http 8000` gives a public `https://` link that works on any phone.

Open the **Debug** section on the page to see the round-trip latency.

**Asking questions (hands-free):** say **"Drishti, …"** followed by a question, e.g.
"Drishti, what's in front of me?", "Drishti, is there a chair?", "Drishti, pause", "Drishti, help".
Or tap anywhere on the screen, wait for "Yes?", and ask without the wake word.
Voice input uses Chrome's speech recognition (Chrome on Android works best).

## Reading text (OCR)

"Drishti, read this" makes the server ask the phone for one sharper, larger photo (960 px by
default) and reads it with EasyOCR. If the photo doesn't arrive within 2.5 s, the sharpest of the
last few live frames is used instead. Text is read top-to-bottom, left-to-right, and the app says
when text is cut off at an edge ("Move the phone back a little").

Try it on a single photo at `POST /debug/ocr` in `/docs`.

| Photo size (CPU) | OCR time |
|---|---|
| 800 px | ~1.4 s |
| 960 px (default) | ~1.8 s |
| 1280 px | ~4.0 s |

With an NVIDIA GPU (CUDA build of PyTorch), set `STILL_MAX_SIDE=1280` in `.env` to read smaller text.
For Hindi or Marathi signs, set `OCR_LANGUAGES=en,hi` or `OCR_LANGUAGES=en,mr`.

## Describing the scene and visual questions

"Drishti, what's in front of me?" and free questions ("What colour is this shirt?", "Where is the
door?") are answered by a vision-language model from a fresh camera photo, in 1-3 spoken sentences.

| Question type | Answered by | Why |
|---|---|---|
| "Is it safe to walk?", "Anything in my way?" | Obstacle detector | Safety is never left to a model's guess |
| "Is there a chair?" | YOLO | Instant, precise left/right/near/far |
| "What's in front of me?", free questions | Vision-language model | Needs real understanding |

Choose the model with `VLM_PROVIDER` in `.env`:

| Provider | Cost | Speed (laptop CPU) | Notes |
|---|---|---|---|
| `local` (default) | Free | ~2-4.5 s | SmolVLM2-500M (Hugging Face, Apache 2.0). Runs offline; photos never leave the computer. ~2 GB download on first start. Good at objects and colours; weaker at reading small text and unusual scenes. |
| `claude` | Paid API | depends on network | Claude Opus 5.5. Much better answers. Needs `ANTHROPIC_API_KEY`. |
| `none` | Free | instant | Object detector only. |

Local model speed tricks (measured on this laptop): image splitting off (~85 instead of ~880 image
tokens, ~5x faster), float32 instead of bfloat16 (bfloat16 was ~6x slower on this CPU), and a
warm-up at startup.

Try a single photo at `POST /debug/ask` in `/docs`. If the model fails or takes over 12 s, the app
answers from the object detector instead, so the user always hears something.

## Recognising money (custom-trained model)

"Drishti, how much is this note?" is answered by a YOLO11n classifier fine-tuned on Indian
banknotes (₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000). Full report: [ml/currency/RESULTS.md](ml/currency/RESULTS.md).

| Metric (581 held-out test notes) | Result |
|---|---|
| Top-1 accuracy | **97.8%** |
| At the app's 0.8 confidence threshold | answers for 95.0% of notes, **99.1%** of those correct |
| CPU time per image | ~43 ms · model size 3.2 MB |

How it was built (`ml/currency/`):
- **Data:** the [Indian Currency Dataset](https://doi.org/10.17632/48ympv8jjf.1) (Veeramsetty, Singal & Badal, 2020, CC BY 4.0).
- **No data leakage:** its ~10,400 files are augmented copies of 4,086 original photos, so the
  train/val/test split (70/15/15) is done **by original photo** and checked: 0 originals appear in two
  splits. One copy per original is used; training adds its own augmentation (lighting, partial
  covering) but **no mirror flips**, since real notes are never mirrored.
- **Safe answers:** a wrong amount is worse than none. Below 0.8 confidence the app says it isn't
  sure and how to hold the note; below 0.65 it says it can't recognise a note. On photos with no
  money at all (street, people, wall, noise, darkness) confidence never went above 0.59, so
  the app never names an amount for them.
- **₹2000 notes** are recognised, with a reminder that they've been withdrawn from circulation.

Reproduce: `python -m ml.currency.prepare_dataset` (downloads ~3.8 GB, keeps ~170 MB), then
`python -m ml.currency.train` (~40 min on a laptop CPU).

Limitations: one note at a time (no totals for several notes yet); the photos come from one phone
in 2019, so new note designs, very worn notes and unusual lighting may do worse.

## Voice intent classifier

Questions are routed by keyword rules first, then a TF-IDF (character n-grams) + Logistic
Regression model for phrasings the rules don't cover:

```powershell
python -m ml.train_intent --compare
```

| Router | Accuracy on 48 hand-written test questions (6 intents) |
|---|---|
| Keyword rules only | 81.2% |
| ML model only | 89.6% |
| Rules first, then model (used by the app) | 95.8% |

The test set is small and the combination was chosen on it, so treat these as rough numbers.
Add more real questions to `ml/intent_data.py` to improve and re-measure.

## Using it without sight

- **One tap anywhere starts it.** Browsers only allow speech and vibration after the user has
  touched the page once, so this first tap can't be skipped. If camera permission was granted before,
  the camera and connection start in the background when the page opens, so the tap is instant.
  With TalkBack on, double-tap anywhere instead.
- **Install it:** in Chrome, menu → *Add to Home screen* / *Install app*. Then "Hey Google, open
  Drishti" opens it.
- **Voice commands** (say "Drishti" first):

  | Say | Does |
  |---|---|
  | pause / resume | Stop or restart obstacle alerts |
  | fewer alerts / more alerts | Only warn about close things, or about everything in the path |
  | speak faster / speak slower | Change speech speed (remembered on the phone) |
  | repeat | Say the last message again |
  | help | List what you can ask |

- **Vibration:** three strong pulses = close obstacle, one pulse = obstacle a few steps away,
  short-long-short = answer arriving, one long buzz = error (connection lost, camera or mic blocked).
- **Settings survive reconnects:** the phone remembers pause / fewer alerts / speech speed and sends
  them again if the connection drops.
- **Battery:** 4 frames per second while moving, 1 per second while the phone is still (motion
  sensor), and none while the screen is off. The screen is kept awake while the app is open.

**Phone test checklist (15 minutes, eyes closed, after a helper opens the app):**
walk toward a chair and a person · say "Drishti, what's in front of me?" · say "Drishti, read this"
at a sign · say "Drishti, fewer alerts", then "speak faster" · turn Wi-Fi off and on again (you should
hear "Connection lost" and then it should recover) · lock and unlock the phone ("Drishti is back").

## Simulate a phone with a video

With the server running, stream a recorded video exactly like the phone would:

```powershell
python -m scripts.live_client tests/videos/walk1.mp4 --fps 4
```

It prints each alert as it would be spoken, plus round-trip latency.

## Test on a recorded video (detection only)

Record a short walk with your phone (camera at chest height) and put it in `tests/videos/`:

```powershell
python -m scripts.run_video tests/videos/walk1.mp4 --fps 3 --save annotated.mp4
```

It prints what the app would say over time, plus detection latency.

## Tests

```powershell
pytest                 # everything (includes the real YOLO model)
pytest -m "not slow"   # fast unit/API tests only
```

## Status

- [x] Section 0 — Setup & FastAPI skeleton
- [x] Section 1 — Detection + spatial language
- [x] Section 2 — Live streaming + obstacle alerts
- [x] Section 3 — Hands-free voice + intent router
- [x] Section 4 — Read text (OCR)
- [x] Section 5 — Scene description + visual Q&A (free local SmolVLM2, optional Claude)
- [x] Section 6 — Accessible always-on client (phone test pending)
- [x] Section 7 — Indian currency recognition (97.8% test accuracy)
- [ ] Section 8 — Performance & deployment
- [ ] Section 9 — Evaluation & showcase
