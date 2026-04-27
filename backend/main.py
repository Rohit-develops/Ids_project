"""
main.py — Phase 4: FastAPI Backend
====================================
The central backend process. Starts the DetectionEngine and
ResponseEngine once at startup, then serves all API endpoints.

Endpoints:
  GET /simulate        → SSE stream of packet-by-packet results
  GET /logs            → paginated log history from SQLite
  GET /blocked         → all blocked packet records
  GET /stats           → aggregate metrics (accuracy, counts, severity)
  GET /health          → engine + DB status check
  POST /reset          → clear DB and reset response engine state
  GET /model-info      → model metadata from model_meta.json

Run:
  uvicorn backend.main:app --reload --port 8000

SSE client (JavaScript):
  const es = new EventSource('/simulate?n=200&delay=0.05');
  es.onmessage = e => console.log(JSON.parse(e.data));
"""

import os
import sys
import json
import logging
import asyncio
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse

# ── Add src/ to path so imports resolve from any working directory ──
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR  = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)

import database as db
from detection_engine import DetectionEngine
from response_engine  import ResponseEngine
from simulate         import run_simulation

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# App
# ──────────────────────────────────────────────
app = FastAPI(
    title="IDS — AI-Driven Intrusion Detection System",
    description="Real-time network intrusion detection with automated response",
    version="1.0.0",
)
@app.get("/")
async def root():
    return {"status": "IDS backend running", "version": "1.0.0"}
# CORS — allow the HTML dashboard (any origin during development)
# In production: restrict origins to your actual frontend domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Singletons — loaded ONCE at startup
# ──────────────────────────────────────────────
engine:    DetectionEngine = None
responder: ResponseEngine  = None


@app.on_event("startup")
async def startup():
    """
    Initialise all long-lived objects at server startup.
    This runs before the first request is accepted.

    Order matters:
      1. DB first — tables must exist before any endpoint writes
      2. DetectionEngine — loads model + scaler + encoders from disk
      3. ResponseEngine  — pure in-memory, no I/O needed
    """
    global engine, responder

    log.info("=" * 50)
    log.info("IDS Backend starting up...")

    # 1. Database
    db.init_db()
    log.info("Database ready")

    # 2. Detection engine (loads model artifacts)
    engine = DetectionEngine()
    log.info("Detection engine ready")

    # 3. Response engine
    responder = ResponseEngine()
    log.info("Response engine ready")

    log.info("All systems operational")
    log.info("=" * 50)


@app.on_event("shutdown")
async def shutdown():
    db.close_connection()
    log.info("Database connection closed")


# ══════════════════════════════════════════════
# /simulate — SSE streaming endpoint
# ══════════════════════════════════════════════
@app.get("/simulate")
async def simulate(
    n:      int   = Query(default=200,  ge=1,   le=5000,  description="Number of packets to process"),
    delay:  float = Query(default=0.05, ge=0.0, le=5.0,   description="Delay between packets in seconds"),
    offset: int   = Query(default=0,   ge=0,              description="Row offset into test CSV"),
    reset:  bool  = Query(default=False,                  description="Reset DB and blocklist before running"),
):
    """
    Server-Sent Events endpoint. Streams one JSON event per packet.

    Each event has a 'type' field:
      'packet'  — normal prediction result (most events)
      'skipped' — packet was already blocked, skipped
      'done'    — final summary, simulation complete
      'error'   — something went wrong for this packet

    Client connects with EventSource — browser handles reconnection.
    Each event: "data: {json}\\n\\n"

    Why SSE over WebSocket:
      - SSE is unidirectional (server → client) which is all we need
      - Native browser EventSource API handles reconnection automatically
      - Simpler to implement than WebSocket for a one-way data stream
      - Works through HTTP/2 and proxies without special handling
    """
    if engine is None or responder is None:
        raise HTTPException(status_code=503, detail="Engine not initialised")

    # Optional reset — fresh simulation run
    if reset:
        responder.reset()
        db.clear_all()
        log.info("Reset requested — cleared DB and response engine state")

    # Start a new DB run record
    run_id = db.start_run()

    async def event_generator():
        """
        Async generator that wraps the synchronous simulation loop.

        The simulation loop (run_simulation) is synchronous because:
          - pandas CSV reading is synchronous
          - sklearn predict() is synchronous
          - SQLite writes are synchronous

        We wrap it with asyncio.to_thread() so the event loop isn't
        blocked — other requests (like /stats polling) can still be
        served while simulation is running.

        Each packet result is yielded as an SSE-formatted string:
          "data: {json}\n\n"
        The double newline is the SSE message delimiter — mandatory.
        """
        loop = asyncio.get_event_loop()

        # Run the blocking simulation in a thread pool
        # collect results via a queue so async can yield them
        import queue
        result_queue = queue.Queue()

        def simulation_thread():
            try:
                for result in run_simulation(
                    engine=engine,
                    responder=responder,
                    db=db,
                    n_packets=n,
                    delay=delay,
                    run_id=run_id,
                    start_offset=offset,
                ):
                    result_queue.put(result)
            except Exception as e:
                result_queue.put({"type": "error", "error": str(e)})
            finally:
                result_queue.put(None)  # sentinel

        # Start simulation in background thread
        import threading
        thread = threading.Thread(target=simulation_thread, daemon=True)
        thread.start()

        # Drain queue and yield SSE events
        while True:
            try:
                # Non-blocking check with small sleep to yield event loop
                item = result_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue

            if item is None:
                break

            # Format as SSE message
            yield f"data: {json.dumps(item)}\n\n"

        # Send a final close signal so the client knows to stop
        yield f"data: {json.dumps({'type': 'stream_end'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            # Prevent nginx/proxies from buffering the SSE stream
            "X-Accel-Buffering":    "no",
            "Cache-Control":        "no-cache",
            "Connection":           "keep-alive",
            # Allow EventSource to reconnect after disconnection
            "Access-Control-Allow-Origin": "*",
        }
    )


# ══════════════════════════════════════════════
# /logs — paginated log history
# ══════════════════════════════════════════════
@app.get("/logs")
async def get_logs(
    limit:  int           = Query(default=100, ge=1, le=1000),
    offset: int           = Query(default=0,   ge=0),
    filter: Optional[str] = Query(default=None, description="'Attack' or 'Normal'"),
):
    """
    Return paginated log entries from SQLite.
    Supports filtering by prediction type.

    Response: { logs: [...], total: int, limit: int, offset: int }
    """
    try:
        logs  = db.get_logs(limit=limit, offset=offset, prediction_filter=filter)
        stats = db.get_stats()
        return JSONResponse({
            "logs":   logs,
            "total":  stats["total_packets"],
            "limit":  limit,
            "offset": offset,
        })
    except Exception as e:
        log.error("/logs error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════
# /blocked — blocklist
# ══════════════════════════════════════════════
@app.get("/blocked")
async def get_blocked(limit: int = Query(default=500, ge=1, le=5000)):
    """
    Return all packets currently on the blocklist.
    Includes severity and confidence at time of blocking.

    Response: { blocked: [...], total: int }
    """
    try:
        blocked = db.get_blocked(limit=limit)
        return JSONResponse({
            "blocked": blocked,
            "total":   len(blocked),
        })
    except Exception as e:
        log.error("/blocked error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════
# /stats — aggregate dashboard metrics
# ══════════════════════════════════════════════
@app.get("/stats")
async def get_stats():
    """
    Aggregate statistics for dashboard summary cards and charts.

    Response includes:
      total_packets, total_attacks, total_normal, total_blocked,
      total_escalated, accuracy, severity_counts breakdown

    Polled by the dashboard every 5 seconds to update summary cards.
    """
    try:
        stats = db.get_stats()
        # Append response engine in-memory state
        if responder:
            re_stats = responder.get_stats()
            stats["in_memory_blocked"]   = re_stats["total_blocked"]
            stats["in_memory_escalated"] = re_stats["total_escalated"]
        return JSONResponse(stats)
    except Exception as e:
        log.error("/stats error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════
# /health — system health check
# ══════════════════════════════════════════════
@app.get("/health")
async def health():
    """
    Check that all system components are operational.
    Used by the dashboard to show a status indicator.

    Returns 200 if everything is ready, 503 if not.
    """
    issues = []

    engine_status = {}
    if engine is None:
        issues.append("Detection engine not loaded")
    else:
        engine_status = engine.health_check()

    db_ok = True
    try:
        db.get_stats()
    except Exception as e:
        issues.append(f"Database error: {e}")
        db_ok = False

    status = "ok" if not issues else "degraded"
    code   = 200 if not issues else 503

    return JSONResponse(
        status_code=code,
        content={
            "status":         status,
            "timestamp":      datetime.now().isoformat(),
            "engine":         engine_status,
            "database":       db_ok,
            "issues":         issues,
        }
    )


# ══════════════════════════════════════════════
# /reset — clear state for a fresh run
# ══════════════════════════════════════════════
@app.post("/reset")
async def reset():
    """
    Clear database and reset response engine state.
    Call this before starting a new simulation session.

    WARNING: This deletes all logs and blocked records.
    """
    try:
        if responder:
            responder.reset()
        db.clear_all()
        log.info("System reset via /reset endpoint")
        return JSONResponse({"status": "reset", "timestamp": datetime.now().isoformat()})
    except Exception as e:
        log.error("/reset error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════
# /model-info — model metadata
# ══════════════════════════════════════════════
@app.get("/model-info")
async def model_info():
    """
    Return model_meta.json — best model name, metrics comparison,
    SHAP top features, training timestamp.
    Used by the dashboard's model info panel.
    """
    meta_path = os.path.join(SRC_DIR, "models", "model_meta.json")
    if not os.path.exists(meta_path):
        raise HTTPException(
            status_code=404,
            detail="model_meta.json not found. Run train.py first."
        )
    with open(meta_path) as f:
        meta = json.load(f)
    return JSONResponse(meta)


# ══════════════════════════════════════════════
# /recent-attacks — live feed for dashboard
# ══════════════════════════════════════════════
@app.get("/recent-attacks")
async def recent_attacks(limit: int = Query(default=20, ge=1, le=100)):
    """
    Return the most recent attack detections.
    Polled every few seconds by the live feed panel in the dashboard.
    """
    try:
        attacks = db.get_recent_attacks(limit=limit)
        return JSONResponse({"attacks": attacks, "count": len(attacks)})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
