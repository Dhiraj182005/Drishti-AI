# Drishti AI — Project Plan

An AI assistant for blind and low-vision people. The app is opened **once** (by the user or by someone helping them) and then runs **hands-free**: the camera streams continuously, the app warns about obstacles on its own, and the user can ask questions by voice at any time ("What's in front of me?", "Read this", "How much is this note?").

**Backend:** Python + FastAPI (all the AI work happens here)
**Client:** A mobile web app (PWA) served by FastAPI.
**Goal:** A finished, deployed, measurable portfolio project.

---

## 1. Features

| # | Feature | Trigger | What happens |
|---|---------|---------|--------------|
| F1 | **Obstacle alerts** | Automatic | Vibration + "Person ahead, close" |
| F2 | **What's around me** | Voice | "2 people ahead, a door on your right" |
| F3 | **Scene description** | "What's in front of me?" | Short spoken description |
| F4 | **Read text (OCR)** | "Read this" / "What is written here?" | Reads signs, labels, documents |
| F5 | **Visual Q&A** | "Is the door open?" / "What colour is this?" | Answers about the current view |
| F6 | **Currency recognition** (custom-trained model) | "How much money is this?" | "500 rupee note" |

**How it's used:**
1. The app is opened (by a helper, by "Hey Google, open Drishti", or with TalkBack). It starts the camera, mic and connection automatically, keeps the screen awake, and says "Drishti is ready".
2. Obstacle alerts play automatically while the user walks.
3. The user says "Drishti, …" to ask something. The answer uses the **latest camera frame**, so there's no photo to take. Tapping anywhere on the screen also starts listening.

**Out of scope:** walking navigation, face recognition, SOS/contacts, user accounts, background mode with the screen off. Optional bonus if time allows: Hindi/Marathi.

---

## 2. Architecture

Everything goes over **one WebSocket connection** per user session.

```
 ┌──────────────────── Phone (PWA, screen kept awake) ────────────────────┐
 │ Camera ── frames 2–5 FPS ─┐                ┌── Speaker (speech)        │
 │ Mic ── wake word + speech ─┤                ├── Vibration patterns     │
 │                            │  WebSocket     │                          │
 └────────────────────────────┼────────────────┼──────────────────────────┘
          up: {frame} / {question}         down: {alert} / {answer}
 ┌────────────────────────────▼────────────────┴──────────────────────────┐
 │                          FastAPI backend                                │
 │  Session state: latest frame · recent alerts                            │
 │                                                                         │
 │  FAST PATH (every frame, < 300 ms)       SLOW PATH (only on a question)  │
 │  YOLO detection                          Intent router                   │
 │   → positions (left/ahead/right)          ├─ OCR                         │
 │   → near/far estimate                     ├─ scene / VQA (VLM)           │
 │   → obstacle check in walking path        └─ currency (custom YOLO)      │
 │   → de-duplicate alerts                                                 │
 │                     ▼                              ▼                    │
 │              Priority queue: urgent alerts > answers                    │
 └─────────────────────────────────────────────────────────────────────────┘
```

- **Fast path vs slow path.** Cheap YOLO runs on every frame. The expensive models run only when the user asks something.
- **Latest frame.** The server keeps the newest good frame per session and uses it to answer questions.
- **Priority.** Obstacle alerts interrupt answers.
- **Don't over-talk.** Each alert is said once and repeated only if the object gets closer.

---

## 3. Tech stack

| Layer | Choice |
|-------|--------|
| API | FastAPI, Uvicorn, Pydantic v2, WebSockets |
| Object detection | Ultralytics YOLO11 nano (export to ONNX later for speed) |
| OCR | EasyOCR |
| Scene description / VQA | A cloud vision-language model API (Claude, Gemini or GPT) |
| Wake word + speech-to-text | Browser Web Speech API (Chrome Android) |
| Text-to-speech | Browser `speechSynthesis` |
| Intent routing | Keyword rules → small trained text classifier |
| Currency | Custom YOLO model trained on Indian notes |
| Client | HTML + vanilla JS PWA (getUserMedia, Wake Lock, Vibration) |
| Deploy | Docker on a cloud VM |
| Testing | pytest, recorded walking videos as a test bench |

---

## 4. Folder structure

```
drishti-ai/
├── app/
│   ├── main.py                 # FastAPI app, load models once at startup
│   ├── config.py               # settings from .env
│   ├── logging_config.py
│   ├── api/
│   │   ├── routes_health.py
│   │   ├── routes_live.py      # WebSocket /ws/live (main endpoint)
│   │   └── routes_debug.py     # REST /detect, /ocr, /describe for testing skills
│   ├── live/
│   │   ├── session.py          # per-connection state (latest frame)
│   │   ├── obstacle.py         # walking-path check, near/far
│   │   ├── alert_manager.py    # de-duplicate, cooldowns, priority
│   │   └── protocol.py         # message types
│   ├── core/
│   │   ├── intent_router.py
│   │   ├── response_builder.py
│   │   └── image_utils.py
│   └── skills/
│       ├── detection.py
│       ├── ocr.py
│       ├── scene.py
│       └── currency.py
├── web/                        # PWA client
├── ml/                         # notebooks + training (currency, intent classifier)
├── models/                     # weights (git-ignored)
├── tests/
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 5. Build sections

### Section 0 — Setup & foundations
- git repo, virtual env, `requirements.txt`, `.gitignore`, `.env.example`.
- FastAPI skeleton: `/health`, config, logging. pytest with tests for it.
- **Done when:** `uvicorn app.main:app --reload` runs, `/docs` opens, tests pass.

### Section 1 — Detection + spatial language
- YOLO loaded once at startup.
- Boxes → 5 horizontal zones (left · slightly left · ahead · slightly right · right) and near/medium/far.
- `POST /detect` for testing single photos.
- Script that runs detection on a **recorded walking video** and prints sentences. This is your test bench.
- **Done when:** a recorded video gives lines like "Chair, slightly left, near".

### Section 2 — Live streaming + obstacle alerts
- WebSocket `/ws/live`: JPEG frames up, alerts down. JSON protocol.
- Drop old frames when the server is busy, so there's never a backlog.
- Obstacle = in the centre walking zone and near or getting closer. Cooldowns per object type.
- Minimal web page that streams the camera, speaks alerts and vibrates.
- Measure frame-to-alert latency; target **< 500 ms**.
- **Done when:** walking toward a chair gives a timely warning without spam.

### Section 3 — Hands-free voice + intent router
- Continuous browser speech recognition; "Drishti …" → `question` message. A tap anywhere also starts listening.
- Pause listening while the app speaks.
- Router v1: keywords. Router v2: train a small text classifier (an ML talking point).
- **Done when:** "Drishti, what's around me?" is answered while alerts keep working.

### Section 4 — Read text (OCR)
- EasyOCR on the sharpest recent frame; natural reading order; filter out junk.
- Tells the user how to get a better picture: "Move closer, hold the phone still."
- **Done when:** "Drishti, read this" reads a sign or label correctly.

### Section 5 — Scene description + visual Q&A
- One wrapper around the vision-language model, with a prompt written for blind users (short, hazards first, left/right/ahead).
- Timeout + fallback to the YOLO summary.
- **Done when:** free-form questions get useful answers within ~3 s.

### Section 6 — Accessible always-on client
- Auto-start, Wake Lock, auto-reconnect, spoken status, vibration patterns.
- Voice commands: "pause", "resume", "fewer alerts".
- Install as a PWA; works with TalkBack; high contrast.
- **Done when:** usable for 15 minutes with eyes closed after opening.

### Section 7 — Indian currency recognition (custom ML)
- Dataset of ₹10–₹500 notes (Kaggle/Roboflow + your own photos), augmentations.
- Train YOLO; report precision, recall, confusion matrix.
- Multiple notes: "500 and 100, total 600 rupees."
- **Done when:** > 95% accuracy on held-out photos.

### Section 8 — Performance & deployment
- Dockerfile, cloud VM, HTTPS.
- Export YOLO to ONNX; load test: how many live users per server at 3 FPS?
- Frames stay in memory only.
- **Done when:** a public HTTPS link works on your phone.

### Section 9 — Evaluation & showcase
- Label recorded walking videos → measure obstacle recall, false alerts, latency.
- Test set of 50–100 frames for OCR / VQA / currency.
- README with architecture diagram + results, 60-second demo video, resume bullet points.

---

## 6. Timeline (part-time, ~10–15 h/week)

| Weeks | Sections | Result |
|-------|----------|--------|
| 1 | 0, 1 | Detection + spatial sentences |
| 2 | 2 | Live obstacle alerts on your phone |
| 3 | 3, 4, 5 | **MVP:** hands-free read / describe / ask |
| 4 | 6, 7 | Accessible client + currency model |
| 5 | 8, 9 | Deployed, measured, demo video |

---

## 7. Design rules

1. **Zero buttons after opening.**
2. **Safety > information.** Alerts interrupt everything.
3. **Don't over-talk.** Short sentences, cooldowns.
4. **Never silent on failure.** Say when the connection drops or it's too dark.
5. **Directions, not pixels.** Use left / right / ahead and near / far.
6. **Privacy.** No frames stored.
7. **Clear notice:** the app does not replace a white cane.
