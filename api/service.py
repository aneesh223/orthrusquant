"""Run the existing analysis and backtest code and shape the output for JSON.

Nothing here makes trading decisions. It calls the same functions as
src/main/input.py and backtester/run_backtest.py and converts pandas and
numpy values into plain Python types.
"""

import math
import os
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytz

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for path in (ROOT, os.path.join(ROOT, "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

import analyzer  # noqa: E402
import market  # noqa: E402
import scraper  # noqa: E402
from src.main.input import strip_terminal_controls, trim_to_lookback  # noqa: E402

FEED_SIZE = 40


class AnalysisError(Exception):
    """A request that ran fine but has nothing to show, e.g. no news."""


def _num(value, digits=None):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, digits) if digits is not None else value


def _iso(value):
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = pytz.utc.localize(value)
        return value.astimezone(pytz.utc).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return _iso(pd.Timestamp(value))
    return str(value)


def _text(value):
    return strip_terminal_controls(value).strip()


def score_headlines(raw_news, ticker):
    """Score every headline the way get_top_headlines does, newest first."""
    if not raw_news:
        return []

    cleaned = [analyzer.clean_headline(headline) for _, headline, _ in raw_news]
    scores = analyzer.get_hybrid_sentiment_batch(cleaned, ticker, batch_size=16)

    items = []
    for (published, headline, source), score in zip(raw_news, scores):
        score = analyzer.validate_target(headline, ticker, score)
        items.append({
            "published": _iso(published),
            "headline": _text(analyzer.remove_source_tags(headline)),
            "source": _text(source),
            "tier": analyzer.categorize_source(source),
            "score": _num(score, 3),
        })
    return items


def _top_story(items, positive):
    if positive:
        best = max(items, key=lambda item: item["score"] or 0.0, default=None)
        return best if best and (best["score"] or 0.0) > 0.1 else None
    worst = min(items, key=lambda item: item["score"] or 0.0, default=None)
    return worst if worst and (worst["score"] or 0.0) < -0.1 else None


def _series(merged_df):
    count_columns = [c for c in merged_df.columns if c.endswith("_Count")]
    rows = []
    for index, row in merged_df.iterrows():
        rows.append({
            "time": _iso(index),
            "sentiment": _num(row.get("Compound_Score"), 4),
            "price": _num(row.get("Close"), 2),
            "articles": int(sum(row[c] for c in count_columns if pd.notna(row[c]))),
        })
    return rows


def _signals(merged_df):
    info = merged_df.attrs.get("data_info", {}) if hasattr(merged_df, "attrs") else {}
    signals = []
    for kind, key in (("BUY", "buy_signals"), ("SELL", "sell_signals")):
        for when, price in info.get(key, []):
            signals.append({"time": _iso(when), "price": _num(price, 2), "type": kind})
    signals.sort(key=lambda s: s["time"] or "")
    return signals


def run_analysis(ticker, strategy, lookback_days):
    strategy = strategy.upper()
    profile, raw_news = scraper.scrape_hybrid(ticker, days=lookback_days)
    company_name, industry, mkt_cap = profile

    if not raw_news:
        raise AnalysisError(f"No news found for {ticker}. Check the ticker or try a longer timeframe.")

    sentiment_df = analyzer.get_sentiment(raw_news, ticker, lookback_days)
    sentiment_df = trim_to_lookback(sentiment_df, lookback_days)
    if sentiment_df.empty:
        raise AnalysisError(f"No relevant news for {ticker} in this timeframe. Try a longer one.")

    verdict = market.calculate_verdict(ticker, sentiment_df, strategy.lower(), lookback_days)
    if not verdict:
        raise AnalysisError(f"Could not score {ticker}. Price data may be unavailable.")
    rec = market.get_trading_recommendation(
        ticker, verdict["Final_Buy_Score"], sentiment_df, strategy=strategy
    )
    merged = market.get_visualization_data(ticker, sentiment_df, lookback_days)
    headlines = score_headlines(raw_news, ticker)
    risk = rec.get("risk_params", {})

    return {
        "ticker": ticker,
        "strategy": strategy,
        "lookback_days": lookback_days,
        "generated_at": _iso(datetime.now(pytz.utc)),
        "company": {
            "name": _text(company_name),
            "industry": _text(industry),
            "market_cap": _text(mkt_cap),
        },
        "scores": {
            "final": _num(verdict["Final_Buy_Score"], 1),
            # BUY/SELL compares this one, not "final", against the thresholds.
            "adjusted": _num(rec.get("adjusted_buy_score", verdict["Final_Buy_Score"]), 2),
            "sentiment": _num(verdict["Sentiment_Health"], 1),
            "technical": _num(verdict["Technical_Score"], 1),
            "history": [
                {"time": _iso(t), "score": _num(s, 2)}
                for t, s in verdict.get("Final_Buy_Scores_Over_Time", [])
            ],
        },
        "signal": {
            "action": _text(rec.get("recommendation")),
            "confidence": _num(rec.get("confidence"), 0),
            "regime": _text(rec.get("market_regime")),
            "buy_threshold": _num(rec.get("buy_threshold"), 2),
            "sell_threshold": _num(rec.get("sell_threshold"), 2),
            "stop_loss_pct": _num(risk.get("stop_loss_pct"), 4),
            "take_profit_pct": _num(risk.get("take_profit_pct"), 4),
            "reasoning": _text(rec.get("reasoning")),
            "explanation": _text(verdict.get("Explanation")),
        },
        "series": _series(merged),
        "signals": _signals(merged),
        "news": {
            "total": len(headlines),
            "best": _top_story(headlines, positive=True),
            "worst": _top_story(headlines, positive=False),
            "recent": headlines[:FEED_SIZE],
        },
    }


def default_backtest_days(strategy):
    return 1825 if strategy.lower() == "momentum" else 3650


def backtest_window(strategy, days=None, start=None, end=None):
    """Same defaults as run_backtest.py: end 15 days ago so the data API is settled."""
    if start and end:
        start_dt = pytz.utc.localize(datetime.combine(start, datetime.min.time()))
        end_dt = pytz.utc.localize(datetime.combine(end, datetime.min.time()))
        return start_dt, end_dt
    end_dt = datetime.now(pytz.utc) - timedelta(days=15)
    return end_dt - timedelta(days=days or default_backtest_days(strategy)), end_dt


def run_backtest(ticker, strategy, initial_cash=10000.0, days=None, start=None, end=None, benchmark=None):
    from backtester.backtester import AlpacaBacktester
    from src import config

    # Without keys the backtester only reports "No price data", which hides the real problem.
    try:
        config.require_api_keys()
    except ValueError:
        raise AnalysisError("Backtests need Alpaca API keys. Add them to .env and restart the server.") from None

    start_dt, end_dt = backtest_window(strategy, days, start, end)
    bt = AlpacaBacktester(ticker, strategy.lower(), initial_cash, benchmark=benchmark)
    results = bt.run(start_dt, end_dt, lookback_days=30)
    return shape_backtest(results)


def shape_backtest(results):
    history = results.get("portfolio_history", [])
    first_price = next((_num(h.get("Price")) for h in history if _num(h.get("Price"))), None)
    initial_cash = _num(results.get("initial_cash"))

    equity = []
    for h in history:
        price = _num(h.get("Price"))
        equity.append({
            "time": _iso(h.get("Date")),
            "value": _num(h.get("Portfolio_Value"), 2),
            "hold": _num(initial_cash * price / first_price, 2) if price and first_price else None,
            "price": _num(price, 2),
            "score": _num(h.get("Final_Buy_Score"), 2),
            "regime": _text(h.get("Market_Regime")),
        })

    trades = []
    for t in results.get("trade_log", []):
        trades.append({
            "time": _iso(t.get("Date")),
            "action": _text(t.get("Action")),
            "shares": _num(t.get("Shares"), 4),
            "price": _num(t.get("Fill_Price", t.get("Price")), 2),
            "amount": _num(t.get("Cost", t.get("Proceeds")), 2),
            "score": _num(t.get("Buy_Score"), 2),
            "cash_after": _num(t.get("Cash_After"), 2),
        })

    return {
        "ticker": results.get("ticker"),
        "strategy": str(results.get("strategy", "")).upper(),
        "start": _iso(results.get("start_date")),
        "end": _iso(results.get("end_date")),
        "eval_start": _iso(results.get("eval_start")),
        "eval_end": _iso(results.get("eval_end")),
        "initial_cash": initial_cash,
        "final_value": _num(results.get("final_portfolio_value"), 2),
        "metrics": {
            "total_return_pct": _num(results.get("total_return_pct"), 2),
            "buy_hold_return_pct": _num(results.get("buy_hold_return_pct"), 2),
            "alpha_pct": _num(results.get("percent_alpha"), 2),
            "dollar_alpha": _num(results.get("dollar_alpha"), 2),
            "cagr_pct": _num(results.get("cagr_pct"), 2),
            "sharpe": _num(results.get("sharpe"), 2),
            "max_drawdown_pct": _num(results.get("max_drawdown_pct"), 2),
            "num_trades": int(results.get("num_trades") or 0),
            "benchmark_ticker": results.get("benchmark_ticker"),
            "benchmark_return_pct": _num(results.get("benchmark_return_pct"), 2),
        },
        "regimes": {
            "initial": _text(results.get("initial_regime")),
            "final": _text(results.get("final_regime")),
        },
        "coverage": {
            "pct": _num(results.get("sentiment_coverage_pct"), 1),
            "fallback_days": int(results.get("neutral_fallback_days") or 0),
            "freshness_days": int(results.get("sentiment_freshness_days") or 0),
        },
        "costs": {
            "commission_bps": _num(results.get("commission_bps")),
            "slippage_bps": _num(results.get("slippage_bps")),
        },
        "params_overlap": bool(results.get("params_tuned_on_eval_window")),
        "equity": equity,
        "trades": trades,
    }
