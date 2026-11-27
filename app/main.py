"""Drishti AI — FastAPI entry point.

Run with:  uvicorn app.main:app --reload
"""

import logging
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load AI models ONCE and keep them on app.state so every request reuses them.
    logger.info("%s v%s starting (%s)", settings.app_name, settings.version, settings.environment)
    app.state.detector = None
    if settings.load_models:
        from app.skills.detection import ObjectDetector

        app.state.detector = ObjectDetector(settings.yolo_model, settings.detection_confidence)

    # Without models (tests), the router uses keyword rules only, so results are deterministic.
    router = IntentRouter(settings.intent_model if settings.load_models else None)
    app.state.assistant = Assistant(router)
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
