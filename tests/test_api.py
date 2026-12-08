"""HTTP layer for the web interface. The analysis and backtest runners are faked."""

import time
from datetime import datetime

import pytest
import pytz
from fastapi.testclient import TestClient

from api.server import create_app

# On Windows, asyncio's event loop builds its self-pipe from a loopback socket
# pair. Allow loopback only; anything else is still blocked.
pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]


def _wait(client, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


@pytest.fixture
def calls():
    return []


@pytest.fixture
def client(calls):
    def analyze(**kwargs):
        calls.append(("analyze", kwargs))
        if kwargs["ticker"] == "FAIL":
            raise RuntimeError("Missing Alpaca API keys: ALPACA_API_KEY")
        return {"ticker": kwargs["ticker"]}

    def backtest(**kwargs):
        calls.append(("backtest", kwargs))
        return {"ticker": kwargs["ticker"]}

    return TestClient(create_app(analyze=analyze, backtest=backtest, serve_frontend=False))


def test_analysis_job_runs_and_returns_result(client, calls):
    res = client.post("/api/analysis", json={"ticker": " tsla ", "strategy": "momentum", "days": 30})
    assert res.status_code == 202
    job = _wait(client, res.json()["id"])
    assert job["status"] == "done"
    assert job["result"] == {"ticker": "TSLA"}
    assert calls == [("analyze", {"ticker": "TSLA", "strategy": "momentum", "lookback_days": 30})]


def test_failed_job_reports_a_readable_error(client):
    res = client.post("/api/analysis", json={"ticker": "FAIL", "strategy": "value", "days": 30})
    job = _wait(client, res.json()["id"])
    assert job["status"] == "failed"
    assert "API keys are not set" in job["error"]


@pytest.mark.parametrize("ticker", ["", "TOOLONGTICKER", "AA PL", "$TSLA", "1ABC"])
def test_bad_tickers_are_rejected(client, ticker):
    res = client.post("/api/analysis", json={"ticker": ticker, "strategy": "value", "days": 30})
    assert res.status_code == 422


def test_backtest_passes_dates_and_cash(client, calls):
    body = {
        "ticker": "aapl",
        "strategy": "value",
        "start": "2019-01-01",
        "end": "2024-01-01",
        "cash": 25000,
        "benchmark": "spy",
    }
    res = client.post("/api/backtests", json=body)
    assert res.status_code == 202
    _wait(client, res.json()["id"])
    _, kwargs = calls[0]
    assert kwargs["ticker"] == "AAPL"
    assert kwargs["benchmark"] == "SPY"
    assert kwargs["initial_cash"] == 25000
    assert str(kwargs["start"]) == "2019-01-01"


@pytest.mark.parametrize("body", [
    {"start": "2024-01-01"},
    {"start": "2024-01-01", "end": "2023-01-01"},
    {"days": 5},
])
def test_backtest_rejects_bad_periods(client, body):
    res = client.post("/api/backtests", json={"ticker": "AAPL", "strategy": "value", **body})
    assert res.status_code == 422


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/nope").status_code == 404


def test_shape_backtest_rebases_hold_line_and_cleans_nan():
    from api.service import shape_backtest

    day1 = pytz.utc.localize(datetime(2024, 1, 2))
    day2 = pytz.utc.localize(datetime(2024, 1, 3))
    results = {
        "ticker": "TEST",
        "strategy": "momentum",
        "start_date": day1,
        "end_date": day2,
        "initial_cash": 1000.0,
        "final_portfolio_value": 1100.0,
        "total_return_pct": 10.0,
        "sharpe": float("nan"),
        "num_trades": 1,
        "portfolio_history": [
            {"Date": day1, "Price": 50.0, "Portfolio_Value": 1000.0, "Final_Buy_Score": 6.0, "Market_Regime": "BULL"},
            {"Date": day2, "Price": 55.0, "Portfolio_Value": 1100.0, "Final_Buy_Score": 6.5, "Market_Regime": "BULL"},
        ],
        "trade_log": [
            {"Date": day1, "Action": "BUY", "Shares": 20, "Price": 50.0, "Fill_Price": 50.05, "Cost": 1001.0, "Buy_Score": 6.0},
        ],
    }
    shaped = shape_backtest(results)
    assert [p["hold"] for p in shaped["equity"]] == [1000.0, 1100.0]
    assert shaped["metrics"]["sharpe"] is None
    assert shaped["trades"][0]["price"] == 50.05
    assert shaped["trades"][0]["amount"] == 1001.0
    assert shaped["equity"][0]["time"].startswith("2024-01-02")


def test_backtest_without_keys_says_so(monkeypatch):
    from api import service
    from src import config

    monkeypatch.setattr(config, "API_KEY", None)
    with pytest.raises(service.AnalysisError, match="Alpaca API keys"):
        service.run_backtest("AAPL", "momentum", days=365)
