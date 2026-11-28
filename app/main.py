"""Drishti AI — FastAPI entry point.

Run with:  uvicorn app.main:app --reload
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import routes_debug, routes_health, routes_live
from app.config import get_settings
from app.core.assistant import Assistant
from app.core.intent_router import IntentRouter
from app.logging_config import setup_logging

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger("drishti")


def _create_vision():
    """The vision-language model for scene description / visual questions (see VLM_PROVIDER)."""
    provider = settings.vlm_provider.lower()

    if provider == "local":
        from app.skills.local_vision import LocalVision

        return LocalVision(
            settings.local_vlm_model,
            max_new_tokens=settings.local_vlm_max_new_tokens,
            timeout_s=settings.vlm_timeout_s,
        )

    if provider == "claude":
        api_key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        if not (api_key or os.environ.get("ANTHROPIC_API_KEY")):
            logger.warning(
                "VLM_PROVIDER=claude but no ANTHROPIC_API_KEY found: detailed questions will use "
                "object detection only. Add ANTHROPIC_API_KEY=... to .env, or use VLM_PROVIDER=local."
            )
            return None
        from app.skills.scene import ClaudeVision

        logger.info("Vision model: %s (effort %s)", settings.vlm_model, settings.vlm_effort)
        return ClaudeVision(settings.vlm_model, settings.vlm_effort, settings.vlm_timeout_s, api_key)

    if provider != "none":
        logger.warning("Unknown VLM_PROVIDER=%r; using object detection only", provider)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load AI models ONCE and keep them on app.state so every request reuses them.
    logger.info("%s v%s starting (%s)", settings.app_name, settings.version, settings.environment)
    app.state.detector = None
    app.state.text_reader = None
    app.state.vision = None
    app.state.currency = None
    if settings.load_models:
        from app.skills.detection import ObjectDetector

        app.state.detector = ObjectDetector(settings.yolo_model, settings.detection_confidence)
        if settings.ocr_enabled:
            from app.skills.ocr import TextReader

            languages = [lang.strip() for lang in settings.ocr_languages.split(",") if lang.strip()]
            app.state.text_reader = TextReader(languages)
        app.state.vision = _create_vision()
        if Path(settings.currency_model).exists():
            from app.skills.currency import CurrencyClassifier

            app.state.currency = CurrencyClassifier(settings.currency_model)
        else:
            logger.warning("No currency model at %s: run `python -m ml.currency.train`", settings.currency_model)

    # Without models (tests), the router uses keyword rules only, so results are deterministic.
    router = IntentRouter(settings.intent_model if settings.load_models else None)
    app.state.assistant = Assistant(
        router,
        text_reader=app.state.text_reader,
        vision=app.state.vision,
        currency=app.state.currency,
        currency_threshold=settings.currency_threshold,
        still_max_side=settings.still_max_side,
        still_timeout_s=settings.still_timeout_s,
    )
    yield
    # Shutdown: release resources here.
    logger.info("Shutting down")


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="AI assistant for blind and low-vision people: live obstacle alerts and hands-free visual questions.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_health.router)
app.include_router(routes_debug.router)
app.include_router(routes_live.router)

# The phone client (web/) is served at "/". Mounted LAST so it doesn't shadow the API routes.
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
