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

## Voice intent classifier

Questions are routed by keyword rules first, then a TF-IDF (character n-grams) + Logistic
Regression model for phrasings the rules don't cover:

```powershell
python -m ml.train_intent --compare
```

| Router | Accuracy on 40 hand-written test questions |
|---|---|
| Keyword rules only | 87.5% |
| ML model only | 87.5% |
| Rules first, then model (used by the app) | 97.5% |

The test set is small and the combination was chosen on it, so treat these as rough numbers.
Add more real questions to `ml/intent_data.py` to improve and re-measure.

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
- [ ] Section 4 — Read text (OCR)
- [ ] Section 5 — Scene description + visual Q&A
- [ ] Section 6 — Accessible always-on client
- [ ] Section 7 — Indian currency recognition
- [ ] Section 8 — Performance & deployment
- [ ] Section 9 — Evaluation & showcase
