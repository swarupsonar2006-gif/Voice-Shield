"""
Voice Shield — FastAPI Application Factory
Real-time voice cloning detection & prevention API (REST + WebSocket).
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analysis, challenge, speakers, system
from app.core.config import settings
from app.services.runtime import init_runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML components once at server startup, release on shutdown."""
    app.state.runtime = init_runtime()
    yield
    app.state.runtime = None
    print("👋 Voice Shield API shutting down.")


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.APP_NAME,
        description="AI-Powered Real-Time Detection and Prevention of Voice Cloning Attacks",
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(system.router)
    application.include_router(analysis.router)
    application.include_router(speakers.router)
    application.include_router(challenge.router)
    return application


app = create_app()
