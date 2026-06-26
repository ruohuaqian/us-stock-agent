"""美股投资 Agent 工具集（基于 yfinance）。"""

from __future__ import annotations

import json
from typing import Annotated

import yfinance as yf
from langchain_core.tools import tool


def _safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


@tool
def get_stock_quote(symbol: Annotated[str, "美股 ticker，如 AAPL、NVDA"]) -> str:
    """获取股票实时行情：最新价、涨跌幅、成交量等。"""
    ticker = yf.Ticker(symbol.upper().strip())
    info = ticker.info or {}
    fast = ticker.fast_info

    price = _safe_float(getattr(fast, "last_price", None)) or _safe_float(
        info.get("regularMarketPrice")
    )
    prev_close = _safe_float(getattr(fast, "previous_close", None)) or _safe_float(
        info.get("previousClose")
    )
    change_pct = None
    if price is not None and prev_close:
        change_pct = (price - prev_close) / prev_close * 100

    payload = {
        "symbol": symbol.upper(),
        "name": info.get("shortName") or info.get("longName"),
        "price": price,
        "currency": info.get("currency", "USD"),
        "previous_close": prev_close,
        "change_percent": round(change_pct, 2) if change_pct is not None else None,
        "day_high": _safe_float(info.get("dayHigh")),
        "day_low": _safe_float(info.get("dayLow")),
        "volume": info.get("volume"),
        "market_state": info.get("marketState"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


@tool
def get_stock_fundamentals(
    symbol: Annotated[str, "美股 ticker，如 MSFT、TSLA"],
) -> str:
    """获取基本面：市值、PE、EPS、营收、利润率、行业等。"""
    info = yf.Ticker(symbol.upper().strip()).info or {}
    payload = {
        "symbol": symbol.upper(),
        "name": info.get("shortName") or info.get("longName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "market_cap": info.get("marketCap"),
        "enterprise_value": info.get("enterpriseValue"),
        "trailing_pe": _safe_float(info.get("trailingPE")),
        "forward_pe": _safe_float(info.get("forwardPE")),
        "peg_ratio": _safe_float(info.get("pegRatio")),
        "eps_trailing": _safe_float(info.get("trailingEps")),
        "eps_forward": _safe_float(info.get("forwardEps")),
        "profit_margin": _safe_float(info.get("profitMargins")),
        "revenue": info.get("totalRevenue"),
        "revenue_growth": _safe_float(info.get("revenueGrowth")),
        "dividend_yield": _safe_float(info.get("dividendYield")),
        "beta": _safe_float(info.get("beta")),
        "52w_high": _safe_float(info.get("fiftyTwoWeekHigh")),
        "52w_low": _safe_float(info.get("fiftyTwoWeekLow")),
        "target_mean_price": _safe_float(info.get("targetMeanPrice")),
        "recommendation_key": info.get("recommendationKey"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


@tool
def get_price_history(
    symbol: Annotated[str, "美股 ticker"],
    period: Annotated[str, "时间范围：1mo, 3mo, 6mo, 1y, 2y, 5y"] = "6mo",
) -> str:
    """获取历史价格摘要：区间涨跌幅、最高/最低、波动率。"""
    hist = yf.Ticker(symbol.upper().strip()).history(period=period)
    if hist.empty:
        return json.dumps({"error": f"未找到 {symbol} 在 {period} 内的历史数据"}, ensure_ascii=False)

    close = hist["Close"]
    start_price = float(close.iloc[0])
    end_price = float(close.iloc[-1])
    total_return = (end_price - start_price) / start_price * 100
    daily_returns = close.pct_change().dropna()
    volatility = float(daily_returns.std() * (252**0.5) * 100)

    payload = {
        "symbol": symbol.upper(),
        "period": period,
        "start_date": str(hist.index[0].date()),
        "end_date": str(hist.index[-1].date()),
        "start_price": round(start_price, 2),
        "end_price": round(end_price, 2),
        "total_return_percent": round(total_return, 2),
        "period_high": round(float(close.max()), 2),
        "period_low": round(float(close.min()), 2),
        "annualized_volatility_percent": round(volatility, 2),
        "trading_days": len(hist),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


@tool
def compare_stocks(
    symbols: Annotated[str, "逗号分隔的 ticker，如 AAPL,MSFT,GOOGL"],
) -> str:
    """横向对比多只股票的关键指标。"""
    tickers = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    rows = []
    for symbol in tickers:
        info = yf.Ticker(symbol).info or {}
        rows.append(
            {
                "symbol": symbol,
                "name": info.get("shortName"),
                "price": _safe_float(info.get("regularMarketPrice")),
                "market_cap_b": round(info.get("marketCap", 0) / 1e9, 2)
                if info.get("marketCap")
                else None,
                "trailing_pe": _safe_float(info.get("trailingPE")),
                "forward_pe": _safe_float(info.get("forwardPE")),
                "revenue_growth": _safe_float(info.get("revenueGrowth")),
                "profit_margin": _safe_float(info.get("profitMargins")),
                "beta": _safe_float(info.get("beta")),
                "dividend_yield": _safe_float(info.get("dividendYield")),
            }
        )
    return json.dumps(rows, ensure_ascii=False, indent=2)


@tool
def search_ticker(
    query: Annotated[str, "公司名或关键词，如 Apple、NVIDIA"],
) -> str:
    """根据公司名搜索可能的 ticker（基于 Yahoo Finance 搜索）。"""
    results = yf.Search(query, max_results=8)
    quotes = getattr(results, "quotes", None) or []
    items = []
    for item in quotes[:8]:
        if isinstance(item, dict):
            items.append(
                {
                    "symbol": item.get("symbol"),
                    "shortname": item.get("shortname") or item.get("longname"),
                    "exchange": item.get("exchange"),
                    "quote_type": item.get("quoteType"),
                }
            )
    if not items:
        return json.dumps({"message": f"未找到与 '{query}' 相关的 ticker"}, ensure_ascii=False)
    return json.dumps(items, ensure_ascii=False, indent=2)


ALL_TOOLS = [
    get_stock_quote,
    get_stock_fundamentals,
    get_price_history,
    compare_stocks,
    search_ticker,
]
