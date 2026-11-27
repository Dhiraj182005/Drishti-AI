import os

# Unit/API tests use fake detectors, so don't load real models at app startup (keeps tests fast).
# Must be set before `app.main` is imported. Tests that need the real model build it themselves.
os.environ.setdefault("LOAD_MODELS", "false")
