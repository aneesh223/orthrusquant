"""HTTP API for the web interface.

Run from the project root:
    uvicorn api.server:app --port 8000

If frontend/dist exists (npm run build), it is served at / as well.
"""

import os
import re
from datetime import date
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

from api.jobs import JobQueue

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
DIST_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")


def _ticker(value: str) -> str:
    value = value.strip().upper()
    if not TICKER_RE.match(value):
        raise ValueError("Ticker should be 1-10 letters, e.g. AAPL or BRK.B")
    return value


class AnalysisRequest(BaseModel):
    ticker: str
    strategy: Literal["value", "momentum"]
    days: int = Field(ge=1, le=730)

    @field_validator("ticker")
    @classmethod
    def _check_ticker(cls, value):
        return _ticker(value)


class BacktestRequest(BaseModel):
    ticker: str
    strategy: Literal["value", "momentum"]
    days: Optional[int] = Field(default=None, ge=30, le=7300)
    start: Optional[date] = None
    end: Optional[date] = None
    cash: float = Field(default=10000.0, gt=0, le=100_000_000)
    benchmark: Optional[str] = None

    @field_validator("ticker")
    @classmethod
    def _check_ticker(cls, value):
        return _ticker(value)

    @field_validator("benchmark")
    @classmethod
    def _check_benchmark(cls, value):
        if value is None or not value.strip():
            return None
        return _ticker(value)

    @model_validator(mode="after")
    def _check_dates(self):
        if (self.start is None) != (self.end is None):
            raise ValueError("Give both a start and an end date, or neither")
        if self.start and self.start >= self.end:
            raise ValueError("Start date must be before the end date")
        if self.end and self.end > date.today():
            raise ValueError("End date can't be in the future")
        return self


def _default_analyze(**kwargs):
    from api import service
    return service.run_analysis(**kwargs)


def _default_backtest(**kwargs):
    from api import service
    return service.run_backtest(**kwargs)


def create_app(analyze=_default_analyze, backtest=_default_backtest, serve_frontend=True):
    app = FastAPI(title="Orthrus", docs_url="/api/docs", openapi_url="/api/openapi.json")
    queue = JobQueue()

    @app.get("/api/health")
    def health():
        from src import config
        return {"ok": True, "alpaca_keys": bool(config.API_KEY and config.API_SECRET)}

    @app.post("/api/analysis", status_code=202)
    def start_analysis(req: AnalysisRequest):
        return queue.submit(
            "analysis", req.model_dump(), analyze,
            ticker=req.ticker, strategy=req.strategy, lookback_days=req.days,
        )

    @app.post("/api/backtests", status_code=202)
    def start_backtest(req: BacktestRequest):
        return queue.submit(
            "backtest", req.model_dump(mode="json"), backtest,
            ticker=req.ticker, strategy=req.strategy, initial_cash=req.cash,
            days=req.days, start=req.start, end=req.end, benchmark=req.benchmark,
        )

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = queue.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found. The server may have restarted.")
        return job

    dist = os.path.abspath(DIST_DIR)
    if serve_frontend and os.path.isdir(dist):
        app.mount("/assets", StaticFiles(directory=os.path.join(dist, "assets")), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(status_code=404)
            candidate = os.path.join(dist, path)
            if path and os.path.isfile(candidate) and os.path.commonpath([dist, os.path.abspath(candidate)]) == dist:
                return FileResponse(candidate)
            return FileResponse(os.path.join(dist, "index.html"))

    return app


app = create_app()
