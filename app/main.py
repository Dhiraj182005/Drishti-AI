"""Drishti AI — FastAPI entry point.

Run with:  uvicorn app.main:app --reload
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_health
from app.config import get_settings
from app.logging_config import setup_logging

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger("drishti")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: AI models (YOLO, OCR, ...) will be loaded here ONCE, in later sections,
    # and stored on app.state so every request reuses them.
    logger.info("%s v%s starting (%s)", settings.app_name, settings.version, settings.environment)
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
