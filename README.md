# Drishti AI

A hands-free AI assistant for blind and low-vision people. The phone camera streams live to a FastAPI backend, which warns about obstacles automatically and answers spoken questions like "What's in front of me?" or "Read this".

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full plan and build sections.

## Run locally (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs

## Tests

```powershell
pytest
```

## Status

- [x] Section 0 — Setup & FastAPI skeleton
- [ ] Section 1 — Detection + spatial language
- [ ] Section 2 — Live streaming + obstacle alerts
- [ ] Section 3 — Hands-free voice + intent router
- [ ] Section 4 — Read text (OCR)
- [ ] Section 5 — Scene description + visual Q&A
- [ ] Section 6 — Accessible always-on client
- [ ] Section 7 — Indian currency recognition
- [ ] Section 8 — Performance & deployment
- [ ] Section 9 — Evaluation & showcase
