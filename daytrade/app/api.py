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
    index_filter: Optional[str] = "all"  # nifty50, nifty100, nifty200, nifty500, or all


class SearchRequest(BaseModel):
    symbols: str  # Comma-separated list of symbols
    provider_mode: Optional[str] = "yfinance"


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


@app.post("/api/search")
def search_symbols(payload: SearchRequest) -> JSONResponse:
    """Search for specific symbols and return their analysis data."""
    import pandas as pd
    from daytrade.providers import YFinanceConfig, YFinanceProvider
    from daytrade.indicators import atr, relative_volume
    
    # Parse comma-separated symbols
    raw_symbols = [s.strip().upper() for s in payload.symbols.split(",") if s.strip()]
    if not raw_symbols:
        return JSONResponse({"error": "No symbols provided"}, status_code=400)
    
    config = load_config()
    suffix = str(config.get("providers.yfinance.suffix", ".NS"))
    
    yf_cfg = YFinanceConfig(
        interval="5m",
        auto_adjust=False,
        prepost=True,
        symbol_suffix=suffix,
    )
    provider = YFinanceProvider(yf_cfg)
    
    results = []
    errors = []
    
    for symbol in raw_symbols:
        try:
            # Fetch daily and intraday data
            daily = provider.get_daily(symbol, lookback_days=30)
            intraday = provider.get_intraday(symbol, interval="5m", lookback_days=5, prepost=True)
            
            if daily.empty:
                errors.append({"symbol": symbol, "error": "No daily data found"})
                continue
            
            daily = daily.sort_values("date")
            
            # Calculate metrics
            last_close = float(daily.iloc[-1]["close"])
            prev_close = float(daily.iloc[-2]["close"]) if len(daily) > 1 else last_close
            avg_volume = float(daily.tail(20)["volume"].mean())
            atr_series = atr(daily["high"], daily["low"], daily["close"], window=14)
            atr_value = float(atr_series.iloc[-1]) if not atr_series.empty else 0.0
            
            # Intraday metrics
            open_price = last_close
            gap_pct = 0.0
            current_volume = 0.0
            rel_vol = 0.0
            high_today = last_close
            low_today = last_close
            
            if not intraday.empty:
                intraday = intraday.sort_values("date")
                first_bar = intraday.iloc[0]
                open_price = float(first_bar["open"])
                gap_pct = ((open_price - prev_close) / prev_close) * 100 if prev_close else 0.0
                current_volume = float(intraday["volume"].sum())
                rel_vol = relative_volume(current_volume, avg_volume)
                high_today = float(intraday["high"].max())
                low_today = float(intraday["low"].min())
            
            results.append({
                "symbol": symbol,
                "last_price": round(last_close, 2),
                "prev_close": round(prev_close, 2),
                "open": round(open_price, 2),
                "high": round(high_today, 2),
                "low": round(low_today, 2),
                "change_pct": round(((last_close - prev_close) / prev_close) * 100, 2) if prev_close else 0,
                "gap_pct": round(gap_pct, 2),
                "volume": int(current_volume),
                "avg_volume": int(avg_volume),
                "rel_volume": round(rel_vol, 2),
                "atr": round(atr_value, 2),
            })
        except Exception as exc:
            errors.append({"symbol": symbol, "error": str(exc)})
    
    return JSONResponse({
        "results": results,
        "errors": errors,
        "total_requested": len(raw_symbols),
        "total_found": len(results),
    })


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
        ctx = coordinator.run(
            provider_mode=payload.provider_mode, 
            progress=state.progress,
            index_filter=payload.index_filter
        )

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


@app.get("/api/presets")
def get_presets() -> JSONResponse:
    """Return available filter presets."""
    config = load_config()
    presets = config.get("presets", {})
    
    # Format presets for frontend
    preset_list = []
    for key, preset in presets.items():
        preset_list.append({
            "id": key,
            "name": preset.get("name", key.title()),
            "description": preset.get("description", ""),
            "gap_pct": preset.get("gap_pct", 2.0),
            "avg_volume": preset.get("avg_volume", 500000),
            "rel_volume": preset.get("rel_volume", 1.5),
            "catalyst": preset.get("catalyst", True),
        })
    
    return JSONResponse({"presets": preset_list})


class ScanWithPresetRequest(BaseModel):
    preset: str = "strict"  # strict, balanced, intraday
    index_filter: Optional[str] = "all"


@app.post("/api/scan/preset")
def run_scan_with_preset(payload: ScanWithPresetRequest) -> JSONResponse:
    """Run scan with a specific filter preset."""
    scan_id = str(uuid.uuid4())
    state = ScanState(scan_id=scan_id)
    state.progress.set_stage("queued", status="Queued")
    with SCANS_LOCK:
        SCANS[scan_id] = state

    thread = threading.Thread(
        target=_run_preset_scan_task, 
        args=(scan_id, payload), 
        daemon=True
    )
    thread.start()
    return JSONResponse({"scan_id": scan_id, "preset": payload.preset})


def _run_preset_scan_task(scan_id: str, payload: ScanWithPresetRequest) -> None:
    """Run scan task with preset filter overrides."""
    with SCANS_LOCK:
        state = SCANS.get(scan_id)
    if state is None:
        return
    
    try:
        state.status = "running"
        state.progress.set_stage("initializing", status="Loading preset configuration")
        
        config = load_config()
        
        # Get preset settings and apply as filter overrides
        presets = config.get("presets", {})
        preset_config = presets.get(payload.preset, presets.get("strict", {}))
        
        # Override config with preset values using the set() method
        if preset_config:
            config.set("filters.min_gap_pct", preset_config.get("gap_pct", 2.0))
            config.set("filters.min_avg_volume", preset_config.get("avg_volume", 500000))
            config.set("filters.min_rel_volume", preset_config.get("rel_volume", 1.5))
            config.set("stocks_in_play.require_catalyst", preset_config.get("catalyst", True))
            
            # For intraday preset, force intraday scanner
            if payload.preset == "intraday":
                config.set("intraday_scanner.trigger_threshold", 9999)  # Always activate
        
        coordinator = Coordinator(config)
        
        ctx = coordinator.run(
            provider_mode="yfinance",
            progress=state.progress,
            index_filter=payload.index_filter,
        )
        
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Day Trading Scanner API")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=8010, type=int)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run("daytrade.app.api:app", host=args.host, port=args.port, reload=True)
    return 0
