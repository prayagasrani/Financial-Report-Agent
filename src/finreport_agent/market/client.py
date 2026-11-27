"""Market data: share prices for valuation ratios (P/E, market cap).

``MockMarketClient`` reads sample_data/market_prices.json (fiscal-year-end
prices for the fictional companies). ``AlphaVantageClient`` fetches a live
quote for real listed tickers (free API key) — used only for "current" prices.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from finreport_agent.logging import get_logger

log = get_logger(__name__)


class MarketClient(Protocol):
    name: str

    def year_end_prices(self, company: str) -> dict[int, float]: ...
    def latest_price(self, company: str) -> float | None: ...


class MockMarketClient:
    name = "mock"

    def __init__(self, data_dir: str | Path):
        path = Path(data_dir) / "market_prices.json"
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self._prices = {
            t: {int(k.replace("FY", "")): float(v) for k, v in by_year.items()}
            for t, by_year in raw.get("price_at_fiscal_year_end", {}).items()
        }

    def year_end_prices(self, company: str) -> dict[int, float]:
        return self._prices.get(company, {})

    def latest_price(self, company: str) -> float | None:
        p = self.year_end_prices(company)
        return p[max(p)] if p else None


class AlphaVantageClient:
    name = "alphavantage"

    def __init__(self, api_key: str, fallback: MockMarketClient | None = None, client=None):
        import httpx

        self._key = api_key
        self._client = client or httpx.Client(base_url="https://www.alphavantage.co", timeout=10.0)
        self._fallback = fallback

    def year_end_prices(self, company: str) -> dict[int, float]:
        return self._fallback.year_end_prices(company) if self._fallback else {}

    def latest_price(self, company: str) -> float | None:
        try:
            resp = self._client.get("/query", params={"function": "GLOBAL_QUOTE", "symbol": company,
                                                      "apikey": self._key})
            resp.raise_for_status()
            price = resp.json().get("Global Quote", {}).get("05. price")
            return float(price) if price else None
        except Exception as exc:  # noqa: BLE001 - market data is optional context
            log.warning("market_quote_failed", company=company, error=str(exc))
            return self._fallback.latest_price(company) if self._fallback else None


def build_market(settings) -> MarketClient:
    mock = MockMarketClient(settings.data_dir)
    if settings.market_provider == "alphavantage" and settings.alphavantage_api_key:
        return AlphaVantageClient(settings.alphavantage_api_key, fallback=mock)
    return mock
