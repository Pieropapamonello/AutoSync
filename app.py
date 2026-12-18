import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from cinejoy_extractor import resolve_cinejoy_wasm
from offset_engine import OffsetEngine
import pacc_redirect
import plugin_jobs


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("AUTOSYNC_DATA_DIR", APP_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "plugin_jobs.db"
raw_proxy = os.getenv("AUTOSYNC_PROXY", "").strip()

offset_engine = OffsetEngine(proxy=raw_proxy)


@asynccontextmanager
async def lifespan(app: FastAPI):
    plugin_jobs.start_worker(offset_engine, DB_PATH)
    yield
    await plugin_jobs.stop_worker()


app = FastAPI(
    title="AutoSync",
    description="Dedicated Audio/Video Offset Correlation & Measurement Service for ToastFlix & PriSynx",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
cors_origins = [item.strip() for item in os.getenv("CORS_ORIGINS", "*").split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Mount plugin jobs router (/plugin/jobs, /plugin/status, /plugin/queue, etc.)
app.include_router(plugin_jobs.router)
# Mount zero-video-byte PaCC 302 session-refresh router (/pacc/...)
app.include_router(pacc_redirect.router)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "AutoSync",
        "version": "1.0.0",
    }


@app.get("/cinejoy/resolve")
async def cinejoy_resolve(
    server: str,
    tmdb: str,
    type: str = "movie",
    season: int | None = None,
    episode: int | None = None,
):
    if not server.strip() or not tmdb.strip().isdigit():
        raise HTTPException(status_code=400, detail="Invalid server or tmdb id")
    try:
        opened = await resolve_cinejoy_wasm(
            server=server.strip(),
            tmdb=tmdb.strip(),
            media_type=type,
            season=season,
            episode=episode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Cinejoy WASM resolve failed: {exc}") from exc
    return JSONResponse(
        content={"status": 200, "result": opened},
        headers={"Cache-Control": "no-store"},
    )
