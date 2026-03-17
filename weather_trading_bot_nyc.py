"""
Polymarket Weather Trading Bot
================================
Automated trading bot for NYC temperature prediction markets on Polymarket.

Strategy:
- Pulls forecasts from multiple weather APIs (NWS, AccuWeather, Open-Meteo)
- Builds a probability distribution over 2°F temperature buckets
- Compares weather-derived probabilities to Polymarket prices
- Places limit orders where edge exceeds configurable threshold

Architecture:
- WeatherAggregator: pulls + averages forecasts from multiple sources
- ProbabilityEngine: converts point forecasts into bucket probabilities
- PolymarketClient: interacts with CLOB API for pricing + order placement
- TradingEngine: orchestrates edge detection and order management
- PaperTradeLogger: records every analysis cycle to SQLite (paper_trading.db)
- Main loop: runs on configurable schedule (default: every 30 min)

Requirements:
    pip install py-clob-client requests numpy scipy python-dotenv

Usage:
    # Dry run (no real orders):
    python weather_trading_bot_nyc.py --dry-run

    # Live trading:
    python weather_trading_bot_nyc.py

    # Single analysis (no loop):
    python weather_trading_bot_nyc.py --once
"""

import os
import json
import time
import logging
import argparse
import sqlite3
import requests
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional, Any
from scipy.stats import norm
from dotenv import load_dotenv

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

@dataclass
class BotConfig:
    """All tunable parameters in one place."""

    # --- Polymarket connection ---
    clob_host: str = "https://clob.polymarket.com"
    gamma_host: str = "https://gamma-api.polymarket.com"
    chain_id: int = 137  # Polygon
    polymarket_api_key: str = ""
    polymarket_api_secret: str = ""
    polymarket_api_passphrase: str = ""
    polymarket_private_key: str = ""
    polymarket_signature_type: int = 1
    polymarket_funder: str = ""

    # --- Weather APIs ---
    # Open-Meteo is free, no API key
    # NWS is free, no API key
    # AccuWeather requires a free API key (50 calls/day on free tier)
    accuweather_api_key: str = ""
    openweathermap_api_key: str = ""

    # LaGuardia Airport coordinates (resolution source)
    lga_lat: float = 40.7731
    lga_lon: float = -73.8712

    # --- Trading parameters ---
    min_edge_cents: float = 4.0        # Minimum edge (in cents) to place a trade
    max_position_per_bucket: float = 20.0  # Max $ to risk on any single bucket
    max_total_exposure: float = 120.0  # Max $ across all positions
    min_yes_price: float = 0.03        # Don't buy Yes below 3 cents
    max_yes_price: float = 0.85        # Don't buy Yes above 85 cents
    min_no_price: float = 0.70         # Don't buy No below 70 cents

    # --- Probability model ---
    forecast_std_1day: float = 2.5     # Std dev of 1-day forecast error (°F)
    forecast_std_2day: float = 3.5     # Std dev of 2-day forecast error (°F)
    forecast_std_3day: float = 5.0     # Std dev of 3-day+ forecast error (°F)
    bucket_width: int = 2              # Polymarket uses 2°F buckets

    # --- Scheduling ---
    poll_interval_seconds: int = 1800  # 30 minutes between cycles
    market_search_tag: str = "highest-temperature-in-nyc"

    # --- Risk ---
    dry_run: bool = True               # If True, log trades but don't execute


# ─────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────

@dataclass
class WeatherForecast:
    """A single forecast from one source."""
    source: str
    target_date: str          # "2026-02-16"
    high_temp_f: float        # Forecasted high in °F
    retrieved_at: str         # ISO timestamp
    confidence: float = 1.0   # Weight for this source (0-1)

@dataclass
class TemperatureBucket:
    """A single Polymarket outcome bucket."""
    label: str           # e.g., "38-39°F"
    low_f: float         # Lower bound (inclusive)
    high_f: float        # Upper bound (inclusive)
    token_id: str        # YES token ID
    no_token_id: str     # NO token ID
    yes_price: float     # Current Yes price (0-1)
    no_price: float      # Current No price (0-1)
    volume: float        # Total volume traded

@dataclass
class TradeSignal:
    """A recommended trade."""
    bucket_label: str
    side: str            # "BUY_YES" or "BUY_NO"
    limit_price: float   # Price to submit
    size_dollars: float  # How much to risk
    edge_cents: float    # Estimated edge in cents
    our_prob: float      # Our estimated probability
    market_prob: float   # Market implied probability
    token_id: str


@dataclass
class LivePosition:
    """Best-effort reconstruction of a live position from filled trades."""
    token_id: str
    size: float
    average_price: float
    notional: float
    trade_count: int
    market: Optional[str] = None
    outcome: Optional[str] = None
    title: Optional[str] = None


@dataclass
class PortfolioSnapshot:
    """Live trading state synced from Polymarket before a cycle starts."""
    synced_at: str
    trading_address: Optional[str]
    positions: list[LivePosition] = field(default_factory=list)
    open_orders: list[dict[str, Any]] = field(default_factory=list)
    total_position_notional: float = 0.0
    total_open_order_notional: float = 0.0
    sync_warnings: list[str] = field(default_factory=list)


# ─────────────────────────────────────────────
# Paper Trade Logger
# ─────────────────────────────────────────────

class PaperTradeLogger:
    """
    Records every bucket evaluated in each analysis cycle to a local SQLite
    database (paper_trading.db).  Zero real-order logic lives here — this is
    a pure append-only observation log.

    Schema
    ------
    trade_cycles
        id               INTEGER PRIMARY KEY
        timestamp        TEXT     -- ISO-8601 UTC
        target_date      TEXT     -- YYYY-MM-DD
        market_question  TEXT
        bucket_label     TEXT
        our_probability  REAL     -- our model's P(yes)
        market_probability REAL   -- market implied P(yes)
        edge_cents       REAL     -- (our_p - market_p) * 100
        side             TEXT     -- BUY_YES / BUY_NO / NO_SIGNAL
        would_have_traded INTEGER -- 1 if a signal was generated, 0 otherwise
        limit_price      REAL     -- proposed limit price (NULL if NO_SIGNAL)
        size_dollars     REAL     -- proposed size in USD (NULL if NO_SIGNAL)
    """

    DB_FILE = "paper_trading.db"

    CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS trade_cycles (
        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp           TEXT    NOT NULL,
        target_date         TEXT    NOT NULL,
        market_question     TEXT    NOT NULL,
        bucket_label        TEXT    NOT NULL,
        our_probability     REAL    NOT NULL,
        market_probability  REAL    NOT NULL,
        edge_cents          REAL    NOT NULL,
        side                TEXT    NOT NULL,
        would_have_traded   INTEGER NOT NULL,
        limit_price         REAL,
        size_dollars        REAL,
        resolved_outcome     TEXT,
        resolved_at          TEXT
    );
    """

    INSERT_SQL = """
    INSERT INTO trade_cycles (
        timestamp, target_date, market_question, bucket_label,
        our_probability, market_probability, edge_cents,
        side, would_have_traded, limit_price, size_dollars
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or self.DB_FILE
        self.logger = logging.getLogger("PaperTradeLogger")
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(self.CREATE_TABLE_SQL)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(trade_cycles)").fetchall()}
            if "resolved_outcome" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN resolved_outcome TEXT")
            if "resolved_at" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN resolved_at TEXT")
            conn.commit()
        self.logger.info(f"Paper trade log: {self.db_path}")

    def log_cycle(
        self,
        target_date: str,
        market_question: str,
        buckets: list[TemperatureBucket],
        our_probs: dict[str, float],
        signals: list[TradeSignal],
    ):
        """
        Log one full market analysis cycle — every bucket gets one row.
        Buckets that triggered a signal are marked would_have_traded=1.
        """
        timestamp = datetime.utcnow().isoformat()

        # Build a lookup from bucket_label → signal (if any)
        signal_map: dict[str, TradeSignal] = {s.bucket_label: s for s in signals}

        rows = []
        for bucket in buckets:
            our_p = our_probs.get(bucket.label, 0.0)
            market_p = bucket.yes_price
            edge = (our_p - market_p) * 100

            sig = signal_map.get(bucket.label)
            if sig:
                side = sig.side
                would_have_traded = 1
                limit_price = sig.limit_price
                size_dollars = sig.size_dollars
            else:
                side = "NO_SIGNAL"
                would_have_traded = 0
                limit_price = None
                size_dollars = None

            rows.append((
                timestamp,
                target_date,
                market_question,
                bucket.label,
                round(our_p, 6),
                round(market_p, 6),
                round(edge, 4),
                side,
                would_have_traded,
                limit_price,
                size_dollars,
            ))

        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(self.INSERT_SQL, rows)
            conn.commit()

        traded_count = sum(1 for r in rows if r[8])  # would_have_traded column
        self.logger.info(
            f"Logged {len(rows)} buckets to {self.db_path} "
            f"({traded_count} would-have-traded)"
        )


# ─────────────────────────────────────────────
# Weather Aggregator
# ─────────────────────────────────────────────

class WeatherAggregator:
    """Pulls forecasts from multiple free weather APIs."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("WeatherAggregator")

    def get_all_forecasts(self, target_date: str) -> list[WeatherForecast]:
        """Pull forecasts from all available sources."""
        forecasts = []

        # Source 1: Open-Meteo (free, no API key)
        f = self._fetch_open_meteo(target_date)
        if f:
            forecasts.append(f)

        # Source 2: NWS API (free, no API key)
        f = self._fetch_nws(target_date)
        if f:
            forecasts.append(f)

        # Source 3: AccuWeather (requires free API key)
        if self.config.accuweather_api_key:
            f = self._fetch_accuweather(target_date)
            if f:
                forecasts.append(f)

        # Source 4: OpenWeatherMap (requires free API key)
        if self.config.openweathermap_api_key:
            f = self._fetch_openweathermap(target_date)
            if f:
                forecasts.append(f)

        self.logger.info(f"Retrieved {len(forecasts)} forecasts for {target_date}")
        for f in forecasts:
            self.logger.info(f"  {f.source}: {f.high_temp_f:.1f}°F (confidence: {f.confidence})")

        return forecasts

    def _fetch_open_meteo(self, target_date: str) -> Optional[WeatherForecast]:
        """Open-Meteo: free, no API key, good quality."""
        try:
            url = "https://api.open-meteo.com/v1/forecast"
            params = {
                "latitude": self.config.lga_lat,
                "longitude": self.config.lga_lon,
                "daily": "temperature_2m_max",
                "temperature_unit": "fahrenheit",
                "timezone": "America/New_York",
                "start_date": target_date,
                "end_date": target_date,
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            high = data["daily"]["temperature_2m_max"][0]

            return WeatherForecast(
                source="Open-Meteo",
                target_date=target_date,
                high_temp_f=high,
                retrieved_at=datetime.utcnow().isoformat(),
                confidence=0.9,  # Good multi-model ensemble
            )
        except Exception as e:
            self.logger.warning(f"Open-Meteo fetch failed: {e}")
            return None

    def _fetch_nws(self, target_date: str) -> Optional[WeatherForecast]:
        """National Weather Service: free, authoritative for US locations."""
        try:
            # Step 1: Get the grid endpoint for LGA
            points_url = f"https://api.weather.gov/points/{self.config.lga_lat},{self.config.lga_lon}"
            headers = {"User-Agent": "WeatherTradingBot/1.0 (contact@example.com)"}
            resp = requests.get(points_url, headers=headers, timeout=10)
            resp.raise_for_status()
            forecast_url = resp.json()["properties"]["forecast"]

            # Step 2: Get the 7-day forecast
            resp = requests.get(forecast_url, headers=headers, timeout=10)
            resp.raise_for_status()
            periods = resp.json()["properties"]["periods"]

            # Find the daytime period matching our target date
            target = datetime.strptime(target_date, "%Y-%m-%d").date()
            for period in periods:
                period_date = datetime.fromisoformat(
                    period["startTime"].replace("Z", "+00:00")
                ).date()
                if period_date == target and period["isDaytime"]:
                    return WeatherForecast(
                        source="NWS",
                        target_date=target_date,
                        high_temp_f=float(period["temperature"]),
                        retrieved_at=datetime.utcnow().isoformat(),
                        confidence=0.95,  # NWS is the gold standard for US
                    )

            self.logger.warning(f"NWS: target date {target_date} not in 7-day forecast")
            return None
        except Exception as e:
            self.logger.warning(f"NWS fetch failed: {e}")
            return None

    def _fetch_accuweather(self, target_date: str) -> Optional[WeatherForecast]:
        """AccuWeather: requires free API key (50 calls/day)."""
        try:
            # LGA location key (pre-looked up)
            location_key = "2627477"
            url = f"http://dataservice.accuweather.com/forecasts/v1/daily/5day/{location_key}"
            params = {"apikey": self.config.accuweather_api_key, "details": "false"}
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()

            target = datetime.strptime(target_date, "%Y-%m-%d").date()
            for day in data["DailyForecasts"]:
                forecast_date = datetime.fromisoformat(
                    day["Date"].replace("Z", "+00:00")
                ).date()
                if forecast_date == target:
                    high_f = day["Temperature"]["Maximum"]["Value"]
                    return WeatherForecast(
                        source="AccuWeather",
                        target_date=target_date,
                        high_temp_f=high_f,
                        retrieved_at=datetime.utcnow().isoformat(),
                        confidence=0.85,
                    )
            return None
        except Exception as e:
            self.logger.warning(f"AccuWeather fetch failed: {e}")
            return None

    def _fetch_openweathermap(self, target_date: str) -> Optional[WeatherForecast]:
        """OpenWeatherMap: requires free API key."""
        try:
            url = "https://api.openweathermap.org/data/3.0/onecall"
            params = {
                "lat": self.config.lga_lat,
                "lon": self.config.lga_lon,
                "appid": self.config.openweathermap_api_key,
                "units": "imperial",
                "exclude": "minutely,hourly,alerts",
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()

            target = datetime.strptime(target_date, "%Y-%m-%d").date()
            for day in data.get("daily", []):
                day_date = datetime.utcfromtimestamp(day["dt"]).date()
                if day_date == target:
                    return WeatherForecast(
                        source="OpenWeatherMap",
                        target_date=target_date,
                        high_temp_f=day["temp"]["max"],
                        retrieved_at=datetime.utcnow().isoformat(),
                        confidence=0.80,
                    )
            return None
        except Exception as e:
            self.logger.warning(f"OpenWeatherMap fetch failed: {e}")
            return None


# ─────────────────────────────────────────────
# Probability Engine
# ─────────────────────────────────────────────

class ProbabilityEngine:
    """Converts point forecasts into bucket probability distributions."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("ProbabilityEngine")

    def compute_probabilities(
        self,
        forecasts: list[WeatherForecast],
        buckets: list[TemperatureBucket],
        days_out: int,
    ) -> dict[str, float]:
        """
        Given multiple forecasts and a set of buckets, compute P(high falls in bucket).

        Uses a weighted average of forecasts as the mean, and a normal distribution
        with std dev based on forecast horizon to model uncertainty.
        """
        if not forecasts:
            self.logger.error("No forecasts available!")
            return {b.label: 1.0 / len(buckets) for b in buckets}  # Uniform

        # Weighted average of forecasts
        weights = np.array([f.confidence for f in forecasts])
        temps = np.array([f.high_temp_f for f in forecasts])
        mean_temp = np.average(temps, weights=weights)

        # Select std dev based on forecast horizon
        if days_out <= 1:
            std = self.config.forecast_std_1day
        elif days_out <= 2:
            std = self.config.forecast_std_2day
        else:
            std = self.config.forecast_std_3day

        # If forecasts disagree, inflate uncertainty
        forecast_spread = np.max(temps) - np.min(temps)
        if forecast_spread > 4.0:
            inflation = 1.0 + (forecast_spread - 4.0) / 10.0
            std *= inflation
            self.logger.info(
                f"Forecast spread={forecast_spread:.1f}°F, inflating std to {std:.2f}"
            )

        self.logger.info(f"Forecast consensus: {mean_temp:.1f}°F ± {std:.1f}°F (σ)")

        # Compute probability for each bucket using normal CDF
        probs = {}
        for bucket in buckets:
            if "or below" in bucket.label or "or lower" in bucket.label:
                # Left tail: P(T <= high_f)
                p = norm.cdf(bucket.high_f + 0.5, loc=mean_temp, scale=std)
            elif "or higher" in bucket.label or "or above" in bucket.label:
                # Right tail: P(T > low_f)
                p = 1.0 - norm.cdf(bucket.low_f - 0.5, loc=mean_temp, scale=std)
            else:
                # Interior bucket: P(low - 0.5 < T <= high + 0.5)
                p_upper = norm.cdf(bucket.high_f + 0.5, loc=mean_temp, scale=std)
                p_lower = norm.cdf(bucket.low_f - 0.5, loc=mean_temp, scale=std)
                p = p_upper - p_lower

            probs[bucket.label] = max(p, 0.001)  # Floor at 0.1%

        # Normalize to sum to 1
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}

        return probs


# ─────────────────────────────────────────────
# Polymarket Client
# ─────────────────────────────────────────────

class PolymarketClient:
    """Handles market discovery, pricing, and order placement."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("PolymarketClient")
        self.clob_client = None

        # Initialize credentialed CLOB client in live mode.
        if not self.config.dry_run:
            try:
                from py_clob_client.client import ClobClient
                from py_clob_client.clob_types import ApiCreds

                private_key = self.config.polymarket_private_key.strip()
                if not private_key:
                    self.logger.warning("POLYMARKET_PRIVATE_KEY missing; CLOB signing disabled")
                    return

                funder = self.config.polymarket_funder.strip() or None
                self.clob_client = ClobClient(
                    self.config.clob_host,
                    key=private_key,
                    chain_id=self.config.chain_id,
                    signature_type=self.config.polymarket_signature_type,
                    funder=funder,
                )
                self.logger.info(
                    f"CLOB signer={self.clob_client.get_address()} sig_type={self.config.polymarket_signature_type} "
                    f"funder={funder or self.clob_client.get_address()}"
                )
                if self.config.polymarket_signature_type in (1, 2) and not funder:
                    self.logger.warning('POLYMARKET_FUNDER not set; proxy wallets can fail with invalid signature')

                # Preferred path: derive active API creds from private key.
                creds_obj = None
                try:
                    creds_obj = self.clob_client.create_or_derive_api_creds()
                    self.logger.info("CLOB creds derived from private key")
                except Exception as derive_err:
                    self.logger.warning(f"CLOB derive creds failed, falling back to env: {derive_err}")
                    api_key = self.config.polymarket_api_key.strip()
                    api_secret = self.config.polymarket_api_secret.strip()
                    api_passphrase = self.config.polymarket_api_passphrase.strip()
                    if api_key and api_secret and api_passphrase:
                        creds_obj = ApiCreds(
                            api_key=api_key,
                            api_secret=api_secret,
                            api_passphrase=api_passphrase,
                        )

                if creds_obj is not None:
                    self.clob_client.set_api_creds(creds_obj)
                else:
                    self.logger.warning("No valid CLOB creds available; authenticated requests may fail")

            except Exception as e:
                self.logger.warning(f"CLOB client init failed: {e}")

    def find_active_weather_markets(self, target_date):
        """
        Find active NYC temperature markets using exact slug lookup on the
        /events endpoint.  Probes target date +-2 days as fallback.

        target_date must be a datetime object.
        Returns a flat list of individual bucket-market dicts, each annotated
        with event_slug and event_title so the caller doesn't need a second
        round-trip.
        """
        from datetime import timedelta

        def build_slug(date):
            month = date.strftime("%B").lower()
            day = str(date.day)  # no leading zero
            year = date.strftime("%Y")
            return f"highest-temperature-in-nyc-on-{month}-{day}-{year}"

        queried_slugs = set()
        collected_slugs = set()
        markets = []

        offsets = [0, 1, -1, 2, -2]
        for offset in offsets:
            probe_date = target_date + timedelta(days=offset)
            slug = build_slug(probe_date)

            if slug in queried_slugs:
                continue
            queried_slugs.add(slug)

            try:
                url = f"https://gamma-api.polymarket.com/events?slug={slug}"
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                events = response.json()

                for event in events:
                    event_slug = event.get("slug", "")
                    if event_slug in collected_slugs:
                        continue
                    collected_slugs.add(event_slug)

                    # Flatten nested bucket markets, tagging each with event metadata
                    nested_markets = event.get("markets", [])
                    for market in nested_markets:
                        market["event_slug"] = event_slug
                        market["event_title"] = event.get("title", event.get("question", "Unknown"))
                        markets.append(market)

            except Exception as e:
                self.logger.warning(f"Slug probe failed for {slug}: {e}")
                continue

        self.logger.info(f"Found {len(markets)} active NYC temperature markets")
        return markets


    def get_market_buckets(self, event_slug: str) -> list[TemperatureBucket]:
        """Fetch the full set of outcome buckets and current prices for a market."""
        try:
            # Get event details from Gamma API
            url = f"{self.config.gamma_host}/events"
            params = {"slug": event_slug}
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            events = resp.json()

            if not events:
                self.logger.warning(f"No event found for slug: {event_slug}")
                return []

            event = events[0]
            buckets = []

            for market in event.get("markets", []):
                label = market.get("groupItemTitle", market.get("question", ""))
                token_ids = market.get("clobTokenIds", ["", ""]) or ["", ""]
                if isinstance(token_ids, str):
                    try:
                        token_ids = json.loads(token_ids)
                    except Exception:
                        token_ids = ["", ""]
                yes_token_id = str(token_ids[0]) if len(token_ids) > 0 else ""
                no_token_id = str(token_ids[1]) if len(token_ids) > 1 else ""

                # Parse temperature range from label
                low_f, high_f = self._parse_bucket_label(label)
                if low_f is None:
                    continue

                # Get current price from CLOB
                raw_price = market.get("outcomePrices", "[0.5,0.5]")
                if isinstance(raw_price, str):
                    try:
                        price_arr = json.loads(raw_price)
                    except Exception:
                        price_arr = [raw_price]
                else:
                    price_arr = raw_price
                yes_price = float(price_arr[0]) if price_arr else 0.5
                no_price = 1.0 - yes_price

                buckets.append(TemperatureBucket(
                    label=label,
                    low_f=low_f,
                    high_f=high_f,
                    token_id=yes_token_id,
                    no_token_id=no_token_id,
                    yes_price=yes_price,
                    no_price=no_price,
                    volume=float(market.get("volume", 0)),
                ))

            # Sort by temperature
            buckets.sort(key=lambda b: b.low_f)
            self.logger.info(f"Loaded {len(buckets)} buckets for {event_slug}")
            return buckets

        except Exception as e:
            self.logger.error(f"Bucket fetch failed: {e}")
            return []

    def get_orderbook(self, token_id: str) -> dict:
        """Fetch the full order book for a token from the CLOB."""
        try:
            url = f"{self.config.clob_host}/book"
            params = {"token_id": token_id}
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            self.logger.warning(f"Orderbook fetch failed for {token_id}: {e}")
            return {}

    def sync_portfolio(self) -> PortfolioSnapshot:
        """
        Best-effort live-state reconciliation.

        We reconstruct current positions from filled trade history and capture
        any currently open orders. This gives the bot a startup/cycle snapshot
        of what it already has on the book before making new decisions.
        """
        snapshot = PortfolioSnapshot(
            synced_at=datetime.utcnow().isoformat(),
            trading_address=None,
        )

        if self.config.dry_run:
            snapshot.sync_warnings.append("dry_run_mode")
            return snapshot

        if self.clob_client is None:
            raise RuntimeError("CLOB client is not initialized; cannot sync live portfolio state")

        try:
            from py_clob_client.clob_types import TradeParams

            trading_address = (self.config.polymarket_funder or "").strip()
            if not trading_address:
                trading_address = self.clob_client.get_address()
            snapshot.trading_address = trading_address

            raw_trades = self.clob_client.get_trades(TradeParams(maker_address=trading_address))
            snapshot.positions = self._positions_from_trades(raw_trades)
            snapshot.total_position_notional = round(
                sum(p.notional for p in snapshot.positions), 2
            )
        except Exception as e:
            raise RuntimeError(f"portfolio position sync failed: {e}") from e

        try:
            raw_orders = self.clob_client.get_orders()
            snapshot.open_orders = raw_orders if isinstance(raw_orders, list) else []
            snapshot.total_open_order_notional = round(
                sum(self._order_notional(o) for o in snapshot.open_orders), 2
            )
        except Exception as e:
            snapshot.sync_warnings.append(f"open_orders_sync_failed: {e}")

        return snapshot

    def _positions_from_trades(self, raw_trades: list[dict[str, Any]]) -> list[LivePosition]:
        """Reconstruct current positive token balances from filled trade history."""
        aggregates: dict[str, dict[str, Any]] = {}

        for trade in raw_trades or []:
            if not isinstance(trade, dict):
                continue

            status = str(
                trade.get("status")
                or trade.get("state")
                or trade.get("trade_status")
                or ""
            ).lower()
            if status and status not in {"matched", "confirmed", "filled", "complete", "completed"}:
                continue

            token_id = str(
                trade.get("asset_id")
                or trade.get("assetId")
                or trade.get("token_id")
                or trade.get("tokenId")
                or ""
            ).strip()
            if not token_id:
                continue

            side = str(trade.get("side") or trade.get("maker_side") or "BUY").upper()
            size = self._to_float(
                trade.get("size")
                or trade.get("filled_size")
                or trade.get("filledSize")
                or trade.get("amount")
                or trade.get("original_size")
                or trade.get("originalSize")
            )
            price = self._to_float(
                trade.get("price")
                or trade.get("matched_price")
                or trade.get("matchedPrice")
                or trade.get("execution_price")
                or trade.get("executionPrice")
            )
            if size <= 0:
                continue

            signed_size = size if side == "BUY" else -size
            rec = aggregates.setdefault(token_id, {
                "size": 0.0,
                "notional": 0.0,
                "buy_notional": 0.0,
                "buy_size": 0.0,
                "trade_count": 0,
                "market": trade.get("market") or trade.get("market_slug") or trade.get("slug"),
                "outcome": trade.get("outcome") or trade.get("sideName") or trade.get("title"),
                "title": trade.get("title") or trade.get("question"),
            })
            rec["size"] += signed_size
            rec["notional"] += signed_size * price
            rec["trade_count"] += 1
            if side == "BUY":
                rec["buy_notional"] += size * price
                rec["buy_size"] += size
            if not rec.get("market"):
                rec["market"] = trade.get("market") or trade.get("market_slug") or trade.get("slug")
            if not rec.get("outcome"):
                rec["outcome"] = trade.get("outcome") or trade.get("sideName") or trade.get("title")
            if not rec.get("title"):
                rec["title"] = trade.get("title") or trade.get("question")

        positions = []
        for token_id, rec in aggregates.items():
            if rec["size"] <= 0:
                continue
            avg_price = rec["buy_notional"] / rec["buy_size"] if rec["buy_size"] > 0 else 0.0
            positions.append(LivePosition(
                token_id=token_id,
                size=round(rec["size"], 6),
                average_price=round(avg_price, 6),
                notional=round(max(rec["notional"], 0.0), 2),
                trade_count=rec["trade_count"],
                market=rec.get("market"),
                outcome=rec.get("outcome"),
                title=rec.get("title"),
            ))

        positions.sort(key=lambda p: p.notional, reverse=True)
        return positions

    def _order_notional(self, order: dict[str, Any]) -> float:
        size = self._to_float(
            order.get("size")
            or order.get("original_size")
            or order.get("originalSize")
            or order.get("remaining_size")
            or order.get("remainingSize")
        )
        price = self._to_float(order.get("price") or order.get("initial_price") or order.get("initialPrice"))
        return round(size * price, 6) if size > 0 and price > 0 else 0.0

    def _to_float(self, value: Any) -> float:
        try:
            if value is None or value == "":
                return 0.0
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def place_limit_order(self, signal: TradeSignal) -> Optional[str]:
        """
        Place a limit order via the CLOB API.
        Returns order ID if successful, None otherwise.
        """
        if self.config.dry_run:
            self.logger.info(
                f"[DRY RUN] Would place {signal.side} on '{signal.bucket_label}' "
                f"@ {signal.limit_price:.3f} for ${signal.size_dollars:.2f} "
                f"(edge: {signal.edge_cents:.1f}¢)"
            )
            return "DRY_RUN_ORDER"

        try:
            from py_clob_client.clob_types import OrderArgs, OrderType

            if self.clob_client is None:
                self.logger.error("  → Order FAILED: CLOB client is not initialized")
                return None

            token_id = signal.token_id
            if not token_id:
                self.logger.error(f"  → Order FAILED: missing token_id for {signal.side}")
                return None

            if signal.limit_price <= 0:
                self.logger.error("  → Order FAILED: invalid limit price")
                return None

            self.logger.info(
                f"[LIVE] Placing {signal.side} on '{signal.bucket_label}' "
                f"@ {signal.limit_price:.3f} for ${signal.size_dollars:.2f}"
            )

            self.logger.info(f"  -> DEBUG token_id: '{token_id}' (len={len(str(token_id))})")

            order_args = OrderArgs(
                token_id=token_id,
                price=signal.limit_price,
                size=signal.size_dollars / signal.limit_price,
                side="BUY",
            )
            signed_order = self.clob_client.create_order(order_args)
            resp = self.clob_client.post_order(signed_order, OrderType.GTC)
            self.logger.info(f"  → Order response: {resp}")
            return resp.get("orderID") or resp.get("id")

        except Exception as e:
            self.logger.error(f"  → Order FAILED: {e}")
            return None

    def _parse_bucket_label(self, label: str) -> tuple[Optional[float], Optional[float]]:
        """Parse a bucket label like '38-39°F' into (38.0, 39.0)."""
        label_clean = label.replace("°F", "").replace("°", "").strip()

        # Handle tail buckets
        if "or below" in label_clean or "or lower" in label_clean:
            num = "".join(c for c in label_clean.split("or")[0] if c.isdigit() or c == "-" or c == ".")
            try:
                val = float(num)
                return (-999.0, val)
            except ValueError:
                return (None, None)

        if "or higher" in label_clean or "or above" in label_clean:
            num = "".join(c for c in label_clean.split("or")[0] if c.isdigit() or c == "-" or c == ".")
            try:
                val = float(num)
                return (val, 999.0)
            except ValueError:
                return (None, None)

        # Handle range buckets like "38-39"
        parts = label_clean.split("-")
        if len(parts) == 2:
            try:
                return (float(parts[0].strip()), float(parts[1].strip()))
            except ValueError:
                pass

        return (None, None)


# ─────────────────────────────────────────────
# Trading Engine
# ─────────────────────────────────────────────

class TradingEngine:
    """Core strategy logic: detect edge and generate trade signals."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("TradingEngine")
        self.active_orders: list[str] = []

    def generate_signals(
        self,
        buckets: list[TemperatureBucket],
        our_probs: dict[str, float],
    ) -> list[TradeSignal]:
        """Compare our probabilities to market prices and generate trade signals."""
        signals = []

        for bucket in buckets:
            our_p = our_probs.get(bucket.label, 0)
            market_p = bucket.yes_price

            # --- Check for BUY YES opportunity ---
            # We think it's more likely than market does
            yes_edge = (our_p - market_p) * 100  # in cents
            if (
                yes_edge >= self.config.min_edge_cents
                and bucket.yes_price >= self.config.min_yes_price
                and bucket.yes_price <= self.config.max_yes_price
            ):
                size = min(
                    self.config.max_position_per_bucket,
                    self._kelly_size(our_p, bucket.yes_price),
                )
                signals.append(TradeSignal(
                    bucket_label=bucket.label,
                    side="BUY_YES",
                    limit_price=bucket.yes_price,
                    size_dollars=size,
                    edge_cents=yes_edge,
                    our_prob=our_p,
                    market_prob=market_p,
                    token_id=bucket.token_id,
                ))

            # --- Check for BUY NO opportunity ---
            # We think it's less likely than market does (sell the Yes)
            no_edge = (market_p - our_p) * 100  # in cents
            if (
                no_edge >= self.config.min_edge_cents
                and bucket.no_price >= self.config.min_no_price
            ):
                size = min(
                    self.config.max_position_per_bucket,
                    self._kelly_size(1 - our_p, bucket.no_price),
                )
                signals.append(TradeSignal(
                    bucket_label=bucket.label,
                    side="BUY_NO",
                    limit_price=bucket.no_price,
                    size_dollars=size,
                    edge_cents=no_edge,
                    our_prob=1 - our_p,
                    market_prob=1 - market_p,
                    token_id=bucket.no_token_id or bucket.token_id,
                ))

        # Sort by edge (best first)
        signals.sort(key=lambda s: s.edge_cents, reverse=True)

        # Enforce total exposure limit
        total_exposure = 0.0
        filtered = []
        for sig in signals:
            if total_exposure + sig.size_dollars <= self.config.max_total_exposure:
                filtered.append(sig)
                total_exposure += sig.size_dollars

        self.logger.info(f"Generated {len(filtered)} trade signals (${total_exposure:.0f} total)")
        return filtered

    def _kelly_size(self, prob: float, price: float) -> float:
        """
        Half-Kelly position sizing.
        Kelly fraction = (bp - q) / b where b = (1/price - 1), p = prob, q = 1-p
        We use half-Kelly for safety.
        """
        if price <= 0 or price >= 1:
            return 0
        b = (1.0 / price) - 1.0  # Odds
        q = 1.0 - prob
        kelly = (b * prob - q) / b
        half_kelly = max(kelly / 2.0, 0)
        return half_kelly * self.config.max_position_per_bucket


# ─────────────────────────────────────────────
# Main Bot
# ─────────────────────────────────────────────

class WeatherTradingBot:
    """Main orchestrator."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("WeatherBot")
        self.weather = WeatherAggregator(config)
        self.probability = ProbabilityEngine(config)
        self.polymarket = PolymarketClient(config)
        self.trading = TradingEngine(config)
        self.paper_logger = PaperTradeLogger()
        self.portfolio_snapshot = PortfolioSnapshot(
            synced_at=datetime.utcnow().isoformat(),
            trading_address=None,
            sync_warnings=["not_synced_yet"],
        )

        if not self.config.dry_run:
            self.refresh_live_state(strict=True, context="startup")

    def refresh_live_state(self, strict: bool = False, context: str = "cycle") -> PortfolioSnapshot:
        """Refresh and log best-effort live portfolio state."""
        try:
            snapshot = self.polymarket.sync_portfolio()
            self.portfolio_snapshot = snapshot
        except Exception as e:
            msg = f"Live portfolio sync failed during {context}: {e}"
            if strict and not self.config.dry_run:
                raise RuntimeError(msg) from e
            self.logger.warning(msg)
            return self.portfolio_snapshot

        self.logger.info(
            f"Live state sync ({context}): positions={len(snapshot.positions)} "
            f"open_orders={len(snapshot.open_orders)} "
            f"position_notional=${snapshot.total_position_notional:.2f} "
            f"open_order_notional=${snapshot.total_open_order_notional:.2f}"
        )
        if snapshot.trading_address:
            self.logger.info(f"Trading address: {snapshot.trading_address}")

        if snapshot.sync_warnings:
            self.logger.warning("Live state sync warnings: " + "; ".join(snapshot.sync_warnings))

        for pos in snapshot.positions[:10]:
            label = pos.title or pos.outcome or pos.market or pos.token_id
            self.logger.info(
                f"  POSITION {label} | token={pos.token_id} | size={pos.size:.4f} "
                f"| avg={pos.average_price:.4f} | notional=${pos.notional:.2f}"
            )
        if len(snapshot.positions) > 10:
            self.logger.info(f"  ... and {len(snapshot.positions) - 10} more live positions")

        return snapshot

    def resolve_past_trades(self):
        """Resolve past would-have-traded rows once their market is closed."""
        today = datetime.now().date().isoformat()

        with sqlite3.connect(self.paper_logger.db_path) as conn:
            unresolved_dates = [
                row[0]
                for row in conn.execute(
                    """
                    SELECT DISTINCT target_date
                    FROM trade_cycles
                    WHERE would_have_traded = 1
                      AND resolved_outcome IS NULL
                      AND target_date < ?
                    ORDER BY target_date
                    """,
                    (today,),
                ).fetchall()
            ]

        if not unresolved_dates:
            return

        for target_date in unresolved_dates:
            slug = f"highest-temperature-in-nyc-on-{target_date}"
            try:
                resp = requests.get(
                    f"{self.config.gamma_host}/markets",
                    params={"slug": slug},
                    timeout=15,
                )
                resp.raise_for_status()
                payload = resp.json()
            except Exception as e:
                self.logger.warning(f"Failed to fetch market for {target_date}: {e}")
                continue

            markets = payload if isinstance(payload, list) else [payload] if isinstance(payload, dict) else []
            market = None
            for m in markets:
                if isinstance(m, dict) and m.get("slug") == slug:
                    market = m
                    break
            if market is None and markets:
                market = markets[0]

            if not isinstance(market, dict) or not market.get("closed", False):
                continue

            outcomes = market.get("outcomes", [])
            outcome_prices = market.get("outcomePrices", [])

            if isinstance(outcomes, str):
                try:
                    outcomes = json.loads(outcomes)
                except Exception:
                    outcomes = []
            if isinstance(outcome_prices, str):
                try:
                    outcome_prices = json.loads(outcome_prices)
                except Exception:
                    outcome_prices = []

            if not isinstance(outcomes, list) or not isinstance(outcome_prices, list):
                continue

            winner = None
            for label, price in zip(outcomes, outcome_prices):
                try:
                    if float(price) >= 0.999:
                        winner = str(label)
                        break
                except Exception:
                    continue

            if not winner:
                continue

            resolved_at = datetime.utcnow().isoformat()
            with sqlite3.connect(self.paper_logger.db_path) as conn:
                conn.execute(
                    """
                    UPDATE trade_cycles
                    SET resolved_outcome = ?,
                        resolved_at = ?
                    WHERE would_have_traded = 1
                      AND resolved_outcome IS NULL
                      AND target_date = ?
                    """,
                    (winner, resolved_at, target_date),
                )
                conn.commit()

            self.logger.info(
                f"Resolved past trades for {target_date}: winner={winner}"
            )

    def run_cycle(self, target_date: Optional[str] = None):
        """Run one full analysis + trading cycle."""
        self.logger.info("=" * 60)
        self.logger.info(f"Starting trading cycle at {datetime.now().isoformat()}")

        # Resolve past trade outcomes before new analysis
        self.resolve_past_trades()

        # Sync live portfolio state before making any new decisions.
        if not self.config.dry_run:
            self.refresh_live_state(strict=True, context="cycle")

        # 1. Determine target date (tomorrow by default)
        if not target_date:
            target_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

        days_out = (
            datetime.strptime(target_date, "%Y-%m-%d").date()
            - datetime.now().date()
        ).days
        self.logger.info(f"Target date: {target_date} ({days_out} day(s) out)")

        # 2. Pull weather forecasts
        forecasts = self.weather.get_all_forecasts(target_date)
        if not forecasts:
            self.logger.error("No forecasts retrieved. Skipping cycle.")
            return

        # 3. Find active Polymarket weather markets for the target date
        # find_active_weather_markets expects a datetime object.
        markets = self.polymarket.find_active_weather_markets(
            datetime.strptime(target_date, "%Y-%m-%d")
        )
        if not markets:
            self.logger.warning("No active NYC weather markets found.")
            return

        # 4. For each market, run analysis
        # find_active_weather_markets returns flat bucket-market dicts annotated
        # with event_slug and event_title.
        today = datetime.now().date()
        seen_event_slugs = set()
        for market in markets:
            slug = market.get("event_slug", "")
            question = market.get("event_title", "Unknown")

            # Each event appears once per bucket market; only analyse each event once
            if slug in seen_event_slugs:
                continue
            seen_event_slugs.add(slug)

            # Skip events whose date has already passed
            end_date_str = market.get("endDate", "")
            if end_date_str:
                try:
                    event_date = datetime.strptime(end_date_str[:10], "%Y-%m-%d").date()
                    if event_date < today:
                        self.logger.info(f"Skipping past market: {slug} (ended {end_date_str[:10]})")
                        continue
                except ValueError:
                    pass
            self.logger.info(f"\nAnalyzing: {question}")

            # 5. Get bucket structure and prices
            buckets = self.polymarket.get_market_buckets(slug)
            if not buckets:
                continue

            # 6. Compute our probability distribution
            our_probs = self.probability.compute_probabilities(
                forecasts, buckets, days_out
            )

            # 7. Display analysis
            self._display_analysis(buckets, our_probs)

            # 8. Generate trade signals
            signals = self.trading.generate_signals(buckets, our_probs)

            # 9. Log every bucket from this cycle to SQLite
            self.paper_logger.log_cycle(
                target_date=target_date,
                market_question=question,
                buckets=buckets,
                our_probs=our_probs,
                signals=signals,
            )

            # 10. Execute trades
            for signal in signals:
                self._display_signal(signal)
                order_id = self.polymarket.place_limit_order(signal)
                if order_id:
                    self.logger.info(f"  → Order placed: {order_id}")

    def _display_analysis(
        self, buckets: list[TemperatureBucket], our_probs: dict[str, float]
    ):
        """Pretty-print the comparison table."""
        self.logger.info("\n" + "-" * 75)
        self.logger.info(
            f"{'Bucket':<16} {'Market':>8} {'Ours':>8} {'Edge':>8} {'Signal':>10}"
        )
        self.logger.info("-" * 75)

        for b in buckets:
            our_p = our_probs.get(b.label, 0)
            edge = (our_p - b.yes_price) * 100
            if abs(edge) >= self.config.min_edge_cents:
                if edge > 0:
                    signal = "BUY YES"
                else:
                    signal = "BUY NO"
            else:
                signal = "—"

            self.logger.info(
                f"{b.label:<16} {b.yes_price:>7.1%} {our_p:>7.1%} "
                f"{edge:>+7.1f}¢ {signal:>10}"
            )
        self.logger.info("-" * 75)

    def _display_signal(self, signal: TradeSignal):
        """Pretty-print a trade signal."""
        self.logger.info(
            f"\n  📊 TRADE: {signal.side} '{signal.bucket_label}' "
            f"@ {signal.limit_price:.3f} for ${signal.size_dollars:.2f}"
        )
        self.logger.info(
            f"     Edge: {signal.edge_cents:.1f}¢ | "
            f"Our P: {signal.our_prob:.1%} | Market P: {signal.market_prob:.1%}"
        )

    def run_loop(self):
        """Continuous trading loop."""
        self.logger.info("Starting continuous trading loop...")
        while True:
            try:
                self.run_cycle()
            except KeyboardInterrupt:
                self.logger.info("Shutting down...")
                break
            except Exception as e:
                self.logger.error(f"Cycle failed: {e}", exc_info=True)

            self.logger.info(
                f"Sleeping {self.config.poll_interval_seconds}s until next cycle..."
            )
            time.sleep(self.config.poll_interval_seconds)


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def main():
    load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))
    parser = argparse.ArgumentParser(description="Polymarket Weather Trading Bot")
    parser.add_argument("--dry-run", action="store_true", default=True,
                        help="Log trades without executing (default: True)")
    parser.add_argument("--live", action="store_true",
                        help="Execute real trades")
    parser.add_argument("--once", action="store_true",
                        help="Run a single cycle then exit")
    parser.add_argument("--date", type=str, default=None,
                        help="Target date (YYYY-MM-DD), default: tomorrow")
    parser.add_argument("--min-edge", type=float, default=4.0,
                        help="Minimum edge in cents to trade (default: 4)")
    parser.add_argument("--max-position", type=float, default=50.0,
                        help="Max $ per bucket (default: 50)")
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Build config
    config = BotConfig(
        dry_run=not args.live,
        min_edge_cents=args.min_edge,
        max_position_per_bucket=args.max_position,
        accuweather_api_key=os.getenv("ACCUWEATHER_API_KEY", ""),
        openweathermap_api_key=os.getenv("OPENWEATHERMAP_API_KEY", ""),
        polymarket_api_key=os.getenv("POLYMARKET_API_KEY", ""),
        polymarket_api_secret=os.getenv("POLYMARKET_API_SECRET", ""),
        polymarket_api_passphrase=os.getenv("POLYMARKET_API_PASSPHRASE", ""),
        polymarket_private_key=os.getenv("POLYMARKET_PRIVATE_KEY", ""),
        polymarket_signature_type=int(os.getenv("POLYMARKET_SIGNATURE_TYPE", "1")),
        polymarket_funder=os.getenv("POLYMARKET_FUNDER", ""),
    )

    if config.dry_run:
        logging.getLogger().info("🔒 DRY RUN MODE — no real trades will be placed")
    else:
        logging.getLogger().info("🔴 LIVE TRADING MODE — real money at risk!")

    bot = WeatherTradingBot(config)

    if args.once:
        bot.run_cycle(target_date=args.date)
    else:
        bot.run_loop()


if __name__ == "__main__":
    main()
