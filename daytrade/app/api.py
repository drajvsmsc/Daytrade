from __future__ import annotations

import argparse
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from daytrade.agents.coordinator import Coordinator
from daytrade.config import load_config
from daytrade.logging import setup_logging
from daytrade.progress import ProgressTracker

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Day Trading Scanner")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class ScanRequest(BaseModel):
    provider_mode: Optional[str] = "groww_fallback"


@dataclass
class ScanState:
    scan_id: str
    status: str = "queued"
    progress: ProgressTracker = field(default_factory=ProgressTracker)
    outputs: Dict[str, Any] = field(default_factory=dict)
    results: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


SCANS: Dict[str, ScanState] = {}
SCANS_LOCK = threading.Lock()


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/scan")
def run_scan(payload: ScanRequest) -> JSONResponse:
    scan_id = str(uuid.uuid4())
    state = ScanState(scan_id=scan_id)
    state.progress.set_stage("queued", status="Queued")
    with SCANS_LOCK:
        SCANS[scan_id] = state

    thread = threading.Thread(target=_run_scan_task, args=(scan_id, payload), daemon=True)
    thread.start()
    return JSONResponse({"scan_id": scan_id})


@app.get("/api/scan/{scan_id}/status")
def scan_status(scan_id: str) -> JSONResponse:
    with SCANS_LOCK:
        state = SCANS.get(scan_id)
    if state is None:
        return JSONResponse({"error": "Scan not found"}, status_code=404)
    return JSONResponse(_serialize_state(state))


@app.get("/api/screener/{strategy}")
def screener(strategy: str) -> JSONResponse:
    config = load_config()
    setup_logging(config.get("app.log_level", "INFO"))
    coordinator = Coordinator(config)
    ctx = coordinator.run(provider_mode=config.get("app.provider_mode"))
    results = ctx.get("signals", {})
    return JSONResponse({"strategy": strategy, "results": [s.__dict__ for s in results.get(strategy, [])]})


def _run_scan_task(scan_id: str, payload: ScanRequest) -> None:
    with SCANS_LOCK:
        state = SCANS.get(scan_id)
    if state is None:
        return

    state.status = "running"
    state.progress.set_stage("starting", status="Initializing scan")

    try:
        config = load_config()
        setup_logging(config.get("app.log_level", "INFO"))
        coordinator = Coordinator(config)
        ctx = coordinator.run(provider_mode=payload.provider_mode, progress=state.progress)

        state.outputs = ctx.get("outputs", {})
        state.results = ctx.get("signals", {})
        state.status = "complete"
        state.finished_at = time.time()
        state.progress.mark_done()
    except Exception as exc:
        state.status = "failed"
        state.error = str(exc)
        state.finished_at = time.time()
        state.progress.set_stage("failed", status="Failed")


def _serialize_state(state: ScanState) -> Dict[str, Any]:
    return {
        "scan_id": state.scan_id,
        "status": state.status,
        "progress": state.progress.to_dict(),
        "outputs": state.outputs,
        "results": {k: [s.__dict__ for s in v] for k, v in state.results.items()},
        "error": state.error,
        "started_at": state.started_at,
        "finished_at": state.finished_at,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Day Trading Scanner API")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=8010, type=int)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run("daytrade.app.api:app", host=args.host, port=args.port, reload=True)
    return 0
