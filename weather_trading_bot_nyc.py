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
import re
import json
import time
import logging
import argparse
import sqlite3
import csv
import io
import zipfile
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
    data_api_host: str = "https://data-api.polymarket.com"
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
    max_total_exposure: float = 120.0  # Hard cap on total live + open-order exposure
    bankroll_dollars: float = 120.0  # Portfolio bankroll used for Kelly sizing when sizing_base_method=bankroll
    sizing_base_method: str = "bankroll"  # Kelly sizing base: bankroll or max_total_exposure
    max_new_event_exposure_pct: float = 0.40  # Max share of total exposure budget allocated to one event in a cycle
    max_new_date_exposure_pct: float = 0.65  # Max share of total exposure budget allocated to one market date in a cycle
    min_yes_price: float = 0.03        # Don't buy Yes below 3 cents
    max_yes_price: float = 0.85        # Don't buy Yes above 85 cents
    min_no_price: float = 0.70         # Don't buy No below 70 cents
    max_no_price: float = 0.92         # Don't buy ultra-expensive No above 92 cents by default
    min_no_edge_cents: float = 6.0     # Require stronger edge for No than Yes by default
    expensive_no_price_threshold: float = 0.88  # Price at which No trades need extra qualification
    expensive_no_extra_edge_cents: float = 4.0  # Additional edge required for expensive No trades
    max_tail_no_prob: float = 0.995    # Skip near-certain tail No trades unless explicitly loosened
    duplicate_price_tolerance: float = 0.01  # Treat open orders within 1c as duplicates
    stale_order_price_tolerance: float = 0.02  # Cancel/reprice if executable price drifts by >2c
    stale_order_max_age_seconds: int = 3600  # 1h max age before an order is considered stale

    # --- Probability model ---
    forecast_std_1day: float = 2.5     # Std dev of 1-day forecast error (°F)
    forecast_std_2day: float = 3.5     # Std dev of 2-day forecast error (°F)
    forecast_std_3day: float = 5.0     # Std dev of 3-day+ forecast error (°F)
    bucket_width: int = 2              # Polymarket uses 2°F buckets
    forecast_cache_ttl_seconds: int = 7200
    weather_alert_cooldown_seconds: int = 1800
    uncertainty_min_std: float = 1.75
    uncertainty_spread_threshold_f: float = 2.0
    uncertainty_spread_penalty_per_f: float = 0.18
    uncertainty_staleness_penalty_per_hour: float = 0.12
    uncertainty_low_source_penalty: float = 0.35
    uncertainty_weight_concentration_penalty: float = 0.25
    probability_floor: float = 0.0     # Optional per-bucket probability floor before normalization
    uncertainty_min_haircut: float = 0.35  # Never let forecast-conviction haircut shrink below this floor
    uncertainty_target_source_count: int = 3  # Haircut reaches full credit at this many sources
    uncertainty_spread_full_penalty_f: float = 12.0  # Spread at/above this gets the max spread penalty
    uncertainty_days_out_full_penalty: int = 5  # Horizon at/above this gets the max horizon penalty
    uncertainty_max_freshness_hours: float = 6.0  # Forecasts older than this take the max freshness penalty

    # --- Scheduling ---
    poll_interval_seconds: int = 1800  # 30 minutes between cycles
    market_search_tag: str = "highest-temperature-in-nyc"

    # --- Risk ---
    dry_run: bool = True               # If True, log trades but don't execute
    require_live_positions_source: bool = True
    live_position_discrepancy_abs_usd: float = 1.0
    live_position_discrepancy_pct: float = 0.10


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
    event_slug: str = ""
    event_title: str = ""
    market_date: str = ""

@dataclass
class ProbabilityDiagnostic:
    """Per-bucket probability diagnostics used for trade qualification."""
    raw_probability: float
    adjusted_probability: float
    floor_applied: bool = False


@dataclass
class SizingContext:
    """Forecast-confidence inputs used to shrink Kelly sizing under uncertainty."""
    source_count: int = 0
    forecast_spread_f: float = 0.0
    days_out: int = 0
    freshest_age_hours: float = 0.0
    haircut: float = 1.0


@dataclass
class TradeSignal:
    """A recommended trade with replay/evaluation metadata."""
    bucket_label: str
    side: str            # "BUY_YES" or "BUY_NO"
    limit_price: float   # Analysis/reference price
    size_dollars: float  # How much to risk
    edge_cents: float    # Action-aligned edge in cents (kept for backwards compatibility)
    our_prob: float      # Our estimated probability for the traded side
    market_prob: float   # Market implied probability for the traded side
    token_id: str
    yes_prob: float = 0.0
    yes_market_prob: float = 0.0
    yes_edge_cents: float = 0.0
    no_prob: float = 0.0
    no_market_prob: float = 0.0
    no_edge_cents: float = 0.0
    executable_price: Optional[float] = None
    suppression_reason: Optional[str] = None
    suppression_details: Optional[str] = None
    event_slug: str = ""
    event_title: str = ""
    market_date: str = ""
    ranking_score: float = 0.0
    current_exposure_dollars: float = 0.0
    open_order_dollars: float = 0.0
    remaining_bucket_capacity: float = 0.0
    remaining_portfolio_capacity: float = 0.0
    uncertainty_haircut: float = 1.0
    sizing_base_dollars: float = 0.0

    @property
    def side_aligned_edge_cents(self) -> float:
        return self.edge_cents


@dataclass
class BucketDecision:
    """Replay/evaluation metadata for one analyzed bucket in a cycle."""
    bucket_label: str
    signal_side: str = "NO_SIGNAL"
    would_have_traded: bool = False
    action_probability: Optional[float] = None
    action_market_probability: Optional[float] = None
    side_aligned_edge_cents: Optional[float] = None
    reference_price: Optional[float] = None
    executable_price: Optional[float] = None
    size_dollars: Optional[float] = None
    suppression_reason: Optional[str] = None
    suppression_details: Optional[str] = None


@dataclass
class LivePosition:
    """Best-effort reconstruction of a live position from filled trades."""
    token_id: str
    size: float
    average_price: float
    notional: float
    current_price: float = 0.0
    market_value: float = 0.0
    trade_count: int = 0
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
    total_position_value: float = 0.0
    total_open_order_notional: float = 0.0
    cash_balance: Optional[float] = None
    account_positions_value: Optional[float] = None
    account_equity: Optional[float] = None
    sync_warnings: list[str] = field(default_factory=list)


@dataclass
class OpenOrderView:
    token_id: str
    side: str
    order_ids: list[str] = field(default_factory=list)
    reserved_notional: float = 0.0
    remaining_size: float = 0.0
    best_price: float = 0.0
    avg_price: float = 0.0
    oldest_ts: Optional[float] = None
    newest_ts: Optional[float] = None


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
        id                        INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp                 TEXT    NOT NULL,
        target_date               TEXT    NOT NULL,
        discovered_market_date    TEXT,
        market_question           TEXT    NOT NULL,
        bucket_label              TEXT    NOT NULL,
        our_probability           REAL    NOT NULL,
        market_probability        REAL    NOT NULL,
        edge_cents                REAL    NOT NULL,
        yes_edge_cents            REAL,
        no_edge_cents             REAL,
        side_aligned_edge_cents   REAL,
        side                      TEXT    NOT NULL,
        signal_side               TEXT,
        action_probability        REAL,
        action_market_probability REAL,
        would_have_traded         INTEGER NOT NULL,
        limit_price               REAL,
        size_dollars              REAL,
        reference_price           REAL,
        executable_price          REAL,
        suppression_reason        TEXT,
        suppression_details       TEXT,
        resolved_outcome          TEXT,
        resolved_at               TEXT,
        resolved_trade_outcome    TEXT,
        resolved_pnl_dollars      REAL,
        resolved_roi              REAL
    );
    """

    INSERT_SQL = """
    INSERT INTO trade_cycles (
        timestamp, target_date, discovered_market_date, market_question, bucket_label,
        our_probability, market_probability, edge_cents,
        yes_edge_cents, no_edge_cents, side_aligned_edge_cents,
        side, signal_side, action_probability, action_market_probability,
        would_have_traded, limit_price, size_dollars,
        reference_price, executable_price, suppression_reason, suppression_details
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """

    CREATE_ACCOUNT_SNAPSHOTS_SQL = """
    CREATE TABLE IF NOT EXISTS account_snapshots (
        id                    INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp             TEXT    NOT NULL,
        wallet                TEXT    NOT NULL,
        cash_balance          REAL,
        positions_value       REAL,
        equity                REAL,
        open_order_notional   REAL    NOT NULL,
        live_risk_value       REAL    NOT NULL,
        positions_count       INTEGER NOT NULL
    );
    """

    INSERT_ACCOUNT_SNAPSHOT_SQL = """
    INSERT INTO account_snapshots (
        timestamp, wallet, cash_balance, positions_value, equity,
        open_order_notional, live_risk_value, positions_count
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or self.DB_FILE
        self.logger = logging.getLogger("PaperTradeLogger")
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(self.CREATE_TABLE_SQL)
            conn.execute(self.CREATE_ACCOUNT_SNAPSHOTS_SQL)
            cols = {row[1] for row in conn.execute("PRAGMA table_info(trade_cycles)").fetchall()}
            if "discovered_market_date" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN discovered_market_date TEXT")
            if "yes_edge_cents" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN yes_edge_cents REAL")
            if "no_edge_cents" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN no_edge_cents REAL")
            if "side_aligned_edge_cents" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN side_aligned_edge_cents REAL")
            if "signal_side" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN signal_side TEXT")
            if "action_probability" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN action_probability REAL")
            if "action_market_probability" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN action_market_probability REAL")
            if "reference_price" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN reference_price REAL")
            if "executable_price" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN executable_price REAL")
            if "suppression_reason" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN suppression_reason TEXT")
            if "suppression_details" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN suppression_details TEXT")
            if "resolved_outcome" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN resolved_outcome TEXT")
            if "resolved_at" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN resolved_at TEXT")
            if "resolved_trade_outcome" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN resolved_trade_outcome TEXT")
            if "resolved_pnl_dollars" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN resolved_pnl_dollars REAL")
            if "resolved_roi" not in cols:
                conn.execute("ALTER TABLE trade_cycles ADD COLUMN resolved_roi REAL")
            conn.commit()
        self.logger.info(f"Paper trade log: {self.db_path}")

    def log_cycle(
        self,
        target_date: str,
        market_question: str,
        buckets: list[TemperatureBucket],
        our_probs: dict[str, float],
        signals: list[TradeSignal],
        discovered_market_date: Optional[str] = None,
        bucket_decisions: Optional[dict[str, BucketDecision]] = None,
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
            yes_edge = (our_p - market_p) * 100
            no_prob = 1 - our_p
            no_market_p = bucket.no_price
            no_edge = (no_prob - no_market_p) * 100

            sig = signal_map.get(bucket.label)
            decision = (bucket_decisions or {}).get(bucket.label)
            if sig:
                side = sig.side
                signal_side = sig.side
                would_have_traded = 1
                limit_price = sig.limit_price
                size_dollars = sig.size_dollars
                action_probability = sig.our_prob
                action_market_probability = sig.market_prob
                side_aligned_edge = sig.side_aligned_edge_cents
                reference_price = sig.limit_price
                executable_price = sig.executable_price
                suppression_reason = sig.suppression_reason
                suppression_details = sig.suppression_details
            elif decision:
                side = decision.signal_side or "NO_SIGNAL"
                signal_side = decision.signal_side or "NO_SIGNAL"
                would_have_traded = 1 if decision.would_have_traded else 0
                limit_price = decision.reference_price
                size_dollars = decision.size_dollars
                action_probability = decision.action_probability
                action_market_probability = decision.action_market_probability
                side_aligned_edge = decision.side_aligned_edge_cents
                reference_price = decision.reference_price
                executable_price = decision.executable_price
                suppression_reason = decision.suppression_reason
                suppression_details = decision.suppression_details
            else:
                side = "NO_SIGNAL"
                signal_side = "NO_SIGNAL"
                would_have_traded = 0
                limit_price = None
                size_dollars = None
                action_probability = None
                action_market_probability = None
                side_aligned_edge = None
                reference_price = None
                executable_price = None
                suppression_reason = None
                suppression_details = None

            rows.append((
                timestamp,
                target_date,
                discovered_market_date,
                market_question,
                bucket.label,
                round(our_p, 6),
                round(market_p, 6),
                round(yes_edge, 4),
                round(yes_edge, 4),
                round(no_edge, 4),
                round(side_aligned_edge, 4) if side_aligned_edge is not None else None,
                side,
                signal_side,
                round(action_probability, 6) if action_probability is not None else None,
                round(action_market_probability, 6) if action_market_probability is not None else None,
                would_have_traded,
                limit_price,
                size_dollars,
                reference_price,
                executable_price,
                suppression_reason,
                suppression_details,
            ))

        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(self.INSERT_SQL, rows)
            conn.commit()

        traded_count = sum(1 for r in rows if r[15])  # would_have_traded column
        self.logger.info(
            f"Logged {len(rows)} buckets to {self.db_path} "
            f"({traded_count} would-have-traded)"
        )

    def log_account_snapshot(self, snapshot: PortfolioSnapshot, live_risk_value: float):
        if not snapshot.trading_address:
            return
        row = (
            snapshot.synced_at,
            snapshot.trading_address,
            snapshot.cash_balance,
            snapshot.account_positions_value,
            snapshot.account_equity,
            snapshot.total_open_order_notional,
            live_risk_value,
            len(snapshot.positions),
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(self.INSERT_ACCOUNT_SNAPSHOT_SQL, row)
            conn.commit()


# ─────────────────────────────────────────────
# Weather Aggregator
# ─────────────────────────────────────────────

class WeatherAggregator:
    """Pulls forecasts from multiple free weather APIs."""

    SOURCE_WEIGHT_BY_HORIZON = {
        "Open-Meteo": (0.96, 0.93, 0.88),
        "NWS": (0.98, 0.95, 0.90),
        "AccuWeather": (0.90, 0.88, 0.84),
        "OpenWeatherMap": (0.86, 0.84, 0.80),
    }

    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("WeatherAggregator")
        self._forecast_cache: dict[str, dict[str, Any]] = {}
        self._last_weather_alert_ts: Optional[float] = None

    def get_all_forecasts(self, target_date: str) -> list[WeatherForecast]:
        """Pull forecasts from all available sources, falling back to a short-lived last-good cache when needed."""
        forecasts: list[WeatherForecast] = []
        failed_sources: list[str] = []
        days_out = self._days_out(target_date)

        source_fetchers: list[tuple[str, Any, bool]] = [
            ("Open-Meteo", self._fetch_open_meteo, True),
            ("NWS", self._fetch_nws, True),
            ("AccuWeather", self._fetch_accuweather, bool(self.config.accuweather_api_key)),
            ("OpenWeatherMap", self._fetch_openweathermap, bool(self.config.openweathermap_api_key)),
        ]

        for source_name, fetcher, enabled in source_fetchers:
            if not enabled:
                continue
            forecast = fetcher(target_date)
            if forecast:
                forecast.confidence = self._source_confidence(forecast.source, days_out)
                forecasts.append(forecast)
            else:
                failed_sources.append(source_name)

        if forecasts:
            self._store_forecast_cache(target_date, forecasts)
            if failed_sources:
                self.logger.warning(
                    f"Weather partial degradation for {target_date}: using {len(forecasts)} source(s), failed={', '.join(failed_sources)}"
                )
            self.logger.info(f"Retrieved {len(forecasts)} forecasts for {target_date}")
            for forecast in forecasts:
                self.logger.info(
                    f"  {forecast.source}: {forecast.high_temp_f:.1f}°F (confidence: {forecast.confidence:.2f})"
                )
            return forecasts

        cached_forecasts = self._get_cached_forecasts(target_date)
        if cached_forecasts:
            age_seconds = self._cache_age_seconds(target_date)
            self._emit_weather_alert(
                f"Weather degraded mode for {target_date}: all live sources failed; reusing {len(cached_forecasts)} cached forecast(s) age={age_seconds:.0f}s"
            )
            return cached_forecasts

        self._emit_weather_alert(
            f"Weather source failure for {target_date}: no live forecasts available and no fresh cache fallback"
        )
        return []

    def _days_out(self, target_date: str) -> int:
        return max((datetime.strptime(target_date, "%Y-%m-%d").date() - datetime.now().date()).days, 0)

    def _source_confidence(self, source: str, days_out: int) -> float:
        short, medium, long = self.SOURCE_WEIGHT_BY_HORIZON.get(source, (0.85, 0.82, 0.78))
        if days_out <= 1:
            return short
        if days_out == 2:
            return medium
        horizon_penalty = min(max(days_out - 2, 0) * 0.02, 0.10)
        return max(long - horizon_penalty, 0.55)

    def _store_forecast_cache(self, target_date: str, forecasts: list[WeatherForecast]) -> None:
        self._forecast_cache[target_date] = {
            "stored_at": time.time(),
            "forecasts": [WeatherForecast(**vars(forecast)) for forecast in forecasts],
        }

    def _cache_age_seconds(self, target_date: str) -> float:
        cached = self._forecast_cache.get(target_date)
        if not cached:
            return float("inf")
        return max(time.time() - float(cached.get("stored_at", 0.0)), 0.0)

    def _get_cached_forecasts(self, target_date: str) -> list[WeatherForecast]:
        cached = self._forecast_cache.get(target_date)
        if not cached:
            return []
        age_seconds = self._cache_age_seconds(target_date)
        if age_seconds > self.config.forecast_cache_ttl_seconds:
            self.logger.warning(
                f"Discarding stale forecast cache for {target_date}: age={age_seconds:.0f}s ttl={self.config.forecast_cache_ttl_seconds}s"
            )
            return []
        forecasts = [WeatherForecast(**vars(forecast)) for forecast in cached.get("forecasts", [])]
        for forecast in forecasts:
            forecast.retrieved_at = datetime.fromtimestamp(float(cached.get("stored_at", time.time()))).isoformat()
        return forecasts

    def _emit_weather_alert(self, message: str) -> None:
        now_ts = time.time()
        if (
            self._last_weather_alert_ts is not None
            and (now_ts - self._last_weather_alert_ts) < self.config.weather_alert_cooldown_seconds
        ):
            self.logger.warning(message)
            return
        self._last_weather_alert_ts = now_ts
        self.logger.error(message)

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
            headers = {"User-Agent": "WeatherTradingBot/1.0 (jarvis@openclaw.local)"}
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
            url = f"https://dataservice.accuweather.com/forecasts/v1/daily/5day/{location_key}"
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
        self.last_probability_diagnostics: dict[str, ProbabilityDiagnostic] = {}

    def estimate_distribution_parameters(
        self,
        forecasts: list[WeatherForecast],
        days_out: int,
    ) -> tuple[float, float, dict[str, float]]:
        if not forecasts:
            raise ValueError("Cannot estimate distribution without forecasts")

        weights = np.array([max(f.confidence, 0.01) for f in forecasts])
        temps = np.array([f.high_temp_f for f in forecasts])
        mean_temp = np.average(temps, weights=weights)
        std = self._base_std_for_horizon(days_out)

        forecast_spread = float(np.max(temps) - np.min(temps)) if len(temps) > 1 else 0.0
        if forecast_spread > self.config.uncertainty_spread_threshold_f:
            std += (forecast_spread - self.config.uncertainty_spread_threshold_f) * self.config.uncertainty_spread_penalty_per_f

        source_count = len(forecasts)
        if source_count <= 1:
            std += self.config.uncertainty_low_source_penalty

        total_weight = float(np.sum(weights)) if float(np.sum(weights)) > 0 else 1.0
        weight_share = float(np.max(weights) / total_weight)
        if weight_share > 0.60:
            std += (weight_share - 0.60) * self.config.uncertainty_weight_concentration_penalty

        oldest_retrieved = min(self._forecast_age_hours(f) for f in forecasts)
        freshest_retrieved = max(self._forecast_age_hours(f) for f in forecasts)
        staleness_hours = max(oldest_retrieved, freshest_retrieved)
        std += staleness_hours * self.config.uncertainty_staleness_penalty_per_hour
        std = max(std, self.config.uncertainty_min_std)

        diagnostics = {
            "forecast_spread": forecast_spread,
            "source_count": float(source_count),
            "weight_share": weight_share,
            "staleness_hours": staleness_hours,
        }
        return mean_temp, std, diagnostics

    def compute_probabilities(
        self,
        forecasts: list[WeatherForecast],
        buckets: list[TemperatureBucket],
        days_out: int,
    ) -> dict[str, float]:
        """
        Given multiple forecasts and a set of buckets, compute P(high falls in bucket).

        Uses a weighted average of forecasts as the mean, and a normal distribution
        with uncertainty widened by horizon, source spread, source count, and forecast freshness.
        """
        if not forecasts:
            self.logger.error("No forecasts available!")
            return {b.label: 1.0 / len(buckets) for b in buckets}  # Uniform

        mean_temp, std, diagnostics = self.estimate_distribution_parameters(forecasts, days_out)

        self.logger.info(
            "Forecast consensus: "
            f"{mean_temp:.1f}°F ± {std:.1f}°F (σ) "
            f"[sources={int(diagnostics['source_count'])}, spread={diagnostics['forecast_spread']:.1f}°F, "
            f"staleness={diagnostics['staleness_hours']:.1f}h, weight_share={diagnostics['weight_share']:.2f}]"
        )

        # Compute probability for each bucket using normal CDF
        raw_probs = {}
        adjusted_probs = {}
        floor_hits = 0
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

            raw_p = max(p, 0.0)
            raw_probs[bucket.label] = raw_p
            adjusted_p = max(raw_p, self.config.probability_floor)
            adjusted_probs[bucket.label] = adjusted_p
            if adjusted_p > raw_p:
                floor_hits += 1

        # Normalize to sum to 1
        total = sum(adjusted_probs.values())
        probs = {k: v / total for k, v in adjusted_probs.items()}
        self.last_probability_diagnostics = {
            bucket.label: ProbabilityDiagnostic(
                raw_probability=raw_probs[bucket.label],
                adjusted_probability=probs[bucket.label],
                floor_applied=adjusted_probs[bucket.label] > raw_probs[bucket.label],
            )
            for bucket in buckets
        }
        if floor_hits:
            self.logger.info(
                f"Probability floor applied to {floor_hits} bucket(s) at floor={self.config.probability_floor:.4f}"
            )

        return probs

    def _base_std_for_horizon(self, days_out: int) -> float:
        if days_out <= 1:
            return self.config.forecast_std_1day
        if days_out == 2:
            return self.config.forecast_std_2day
        extra_days = min(max(days_out - 2, 0), 5)
        return self.config.forecast_std_2day + ((self.config.forecast_std_3day - self.config.forecast_std_2day) * min(extra_days / 2.0, 1.0))

    def _forecast_age_hours(self, forecast: WeatherForecast) -> float:
        raw = str(forecast.retrieved_at).strip().replace("Z", "+00:00")
        try:
            retrieved = datetime.fromisoformat(raw)
        except ValueError:
            return 0.0
        if retrieved.tzinfo is not None:
            retrieved = retrieved.astimezone().replace(tzinfo=None)
        return max((datetime.now() - retrieved).total_seconds() / 3600.0, 0.0)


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
            self._reinit_clob_client()

    def _reinit_clob_client(self):
        """Build a fresh authenticated CLOB client. Called at init and
        at the top of each live trading cycle to ensure the session is
        bound to the current VPN exit IP."""
        self.clob_client = None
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
                f"CLOB signer={self.clob_client.get_address()} "
                f"sig_type={self.config.polymarket_signature_type} "
                f"funder={funder or self.clob_client.get_address()}"
            )
            if self.config.polymarket_signature_type in (1, 2) and not funder:
                self.logger.warning(
                    "POLYMARKET_FUNDER not set; proxy wallets can fail with invalid signature"
                )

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
                    event_slug=event_slug,
                    event_title=event.get("title", ""),
                    market_date=str(event.get("endDate", "") or "")[:10],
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
        Live-state reconciliation with authoritative holdings as the primary source.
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

        trading_address = (self.config.polymarket_funder or "").strip()
        if not trading_address:
            trading_address = self.clob_client.get_address()
        snapshot.trading_address = trading_address

        try:
            raw_orders = self.clob_client.get_orders()
            snapshot.open_orders = raw_orders if isinstance(raw_orders, list) else []
            snapshot.total_open_order_notional = round(
                sum(self._safe_order_notional(o) for o in snapshot.open_orders), 2
            )
        except Exception as e:
            snapshot.sync_warnings.append(f"open_orders_sync_failed: {e}")

        live_err = None
        raw_live_positions = None
        try:
            raw_live_positions = self._get_live_positions(trading_address)
            snapshot.positions = self._positions_from_live_holdings(raw_live_positions)
            snapshot.total_position_notional = round(sum(p.notional for p in snapshot.positions), 2)
            snapshot.total_position_value = round(sum(self._position_live_exposure(p) for p in snapshot.positions), 2)
            snapshot.sync_warnings.append("positions_source=live_holdings")
        except Exception as e:
            live_err = e
            snapshot.sync_warnings.append(f"live_positions_sync_failed: {e}")
            if self.config.require_live_positions_source:
                raise RuntimeError(f"authoritative live positions unavailable: {e}") from e

        try:
            accounting = self._get_accounting_snapshot(trading_address)
            snapshot.cash_balance = accounting.get("cash_balance")
            snapshot.account_positions_value = accounting.get("positions_value")
            snapshot.account_equity = accounting.get("equity")
        except Exception as e:
            snapshot.sync_warnings.append(f"accounting_snapshot_failed: {e}")

        # Always run shadow reconstruction for validation/logging if possible.
        try:
            from py_clob_client.clob_types import TradeParams
            raw_trades = self.clob_client.get_trades(TradeParams(maker_address=trading_address))
            reconstructed_positions = self._positions_from_trades(raw_trades)
            self._log_position_discrepancy(snapshot.positions, reconstructed_positions)
            if not snapshot.positions and not self.config.require_live_positions_source:
                snapshot.positions = reconstructed_positions
                snapshot.total_position_notional = round(sum(p.notional for p in snapshot.positions), 2)
                snapshot.total_position_value = round(sum(self._position_live_exposure(p) for p in snapshot.positions), 2)
                snapshot.sync_warnings.append("positions_source=trade_reconstruction_shadow_fallback")
        except Exception as e:
            snapshot.sync_warnings.append(f"trade_reconstruction_shadow_failed: {e}")
            if live_err and self.config.require_live_positions_source:
                raise RuntimeError(f"authoritative live positions unavailable and shadow reconstruction failed: {e}") from e

        return snapshot

    def _get_live_positions(self, trading_address: str) -> list[dict[str, Any]]:
        params = {
            "user": trading_address,
            "sizeThreshold": 0,
            "limit": 500,
            "offset": 0,
        }
        resp = requests.get(f"{self.config.data_api_host}/positions", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            raise RuntimeError(f"unexpected positions response shape: {type(data).__name__}")
        return data

    def _get_accounting_snapshot(self, trading_address: str) -> dict[str, float]:
        resp = requests.get(
            f"{self.config.data_api_host}/v1/accounting/snapshot",
            params={"user": trading_address},
            timeout=30,
        )
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            if "equity.csv" not in zf.namelist():
                raise RuntimeError("equity.csv missing from accounting snapshot")
            with zf.open("equity.csv") as fh:
                rows = list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")))
        if not rows:
            raise RuntimeError("empty equity.csv in accounting snapshot")
        row = rows[0]
        return {
            "cash_balance": round(self._to_float(row.get("cashBalance")), 2),
            "positions_value": round(self._to_float(row.get("positionsValue")), 2),
            "equity": round(self._to_float(row.get("equity")), 2),
        }

    def _position_live_exposure(self, pos: LivePosition) -> float:
        """Use current marked/live value for risk, never historical gross trade notional."""
        if pos.market_value and pos.market_value > 0:
            return round(pos.market_value, 2)
        if pos.current_price and pos.current_price > 0 and pos.size > 0:
            return round(pos.current_price * pos.size, 2)
        if pos.average_price and pos.average_price > 0 and pos.size > 0:
            return round(pos.average_price * pos.size, 2)
        return 0.0

    def _positions_from_live_holdings(self, raw_positions: list[dict[str, Any]]) -> list[LivePosition]:
        positions: list[LivePosition] = []
        for item in raw_positions or []:
            if not isinstance(item, dict):
                continue
            token_id = str(item.get("asset") or item.get("asset_id") or item.get("token_id") or "").strip()
            if not token_id:
                continue
            size = self._to_float(item.get("size"))
            if size <= 0:
                continue
            avg_price = self._to_float(item.get("avgPrice") or item.get("avg_price"))
            cur_price = self._to_float(item.get("curPrice") or item.get("cur_price") or item.get("price"))
            current_value = self._to_float(item.get("currentValue") or item.get("current_value"))
            if cur_price <= 0 and current_value > 0 and size > 0:
                cur_price = current_value / size

            # Trust the positions API for live holdings. If it reports zero current value,
            # do not synthesize extra exposure from the order book for settled/dust rows.
            market_value = round(current_value if current_value > 0 else 0.0, 2)
            if market_value <= 0:
                continue

            cost_basis = round(self._to_float(item.get("initialValue") or item.get("initial_value") or (avg_price * size)), 2)
            positions.append(LivePosition(
                token_id=token_id,
                size=round(size, 6),
                average_price=round(avg_price, 6),
                notional=cost_basis,
                current_price=round(cur_price, 6),
                market_value=market_value,
                trade_count=0,
                market=item.get("conditionId") or item.get("slug") or item.get("eventSlug"),
                outcome=item.get("outcome"),
                title=item.get("title"),
            ))
        positions.sort(key=lambda p: p.market_value, reverse=True)
        return positions

    def _log_position_discrepancy(self, live_positions: list[LivePosition], reconstructed_positions: list[LivePosition]) -> None:
        live_value = round(sum(self._position_live_exposure(p) for p in live_positions), 2)
        recon_value = round(sum(self._position_live_exposure(p) for p in reconstructed_positions), 2)
        delta = abs(live_value - recon_value)
        pct = (delta / live_value) if live_value > 0 else (1.0 if delta > 0 else 0.0)
        if delta > self.config.live_position_discrepancy_abs_usd or pct > self.config.live_position_discrepancy_pct:
            self.logger.warning(
                f"LIVE POSITION DISCREPANCY: live=${live_value:.2f} reconstructed=${recon_value:.2f} delta=${delta:.2f} pct={pct:.2%}"
            )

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
            current_price = self._estimate_token_price(token_id)
            positions.append(LivePosition(
                token_id=token_id,
                size=round(rec["size"], 6),
                average_price=round(avg_price, 6),
                notional=round(max(rec["notional"], 0.0), 2),
                current_price=round(current_price, 6),
                market_value=round(rec["size"] * current_price, 2),
                trade_count=rec["trade_count"],
                market=rec.get("market"),
                outcome=rec.get("outcome"),
                title=rec.get("title"),
            ))

        positions.sort(key=lambda p: p.market_value or p.notional, reverse=True)
        return positions

    def _safe_order_notional(self, order: dict[str, Any]) -> float:
        size = self._to_float(
            order.get("size")
            or order.get("original_size")
            or order.get("originalSize")
            or order.get("remaining_size")
            or order.get("remainingSize")
        )
        price = self._to_float(order.get("price") or order.get("initial_price") or order.get("initialPrice"))
        return round(size * price, 6) if size > 0 and price > 0 else 0.0

    def _estimate_token_price(self, token_id: str) -> float:
        """Best-effort current token mark price from the order book."""
        book = self.get_orderbook(token_id)
        if not isinstance(book, dict):
            return 0.0

        bids = book.get("bids") or []
        asks = book.get("asks") or []

        best_bid = self._best_book_price(bids, prefer_max=True)
        best_ask = self._best_book_price(asks, prefer_max=False)

        if best_bid > 0 and best_ask > 0:
            return (best_bid + best_ask) / 2.0
        if best_bid > 0:
            return best_bid
        if best_ask > 0:
            return best_ask
        return 0.0

    def _best_book_price(self, levels: Any, prefer_max: bool) -> float:
        prices = []
        for level in levels or []:
            if isinstance(level, dict):
                price = self._to_float(
                    level.get("price")
                    or level.get("p")
                    or level.get("rate")
                )
            elif isinstance(level, (list, tuple)) and level:
                price = self._to_float(level[0])
            else:
                price = 0.0
            if price > 0:
                prices.append(price)
        if not prices:
            return 0.0
        return max(prices) if prefer_max else min(prices)

    def _to_float(self, value: Any) -> float:
        try:
            if value is None or value == "":
                return 0.0
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def cancel_orders(self, order_ids: list[str]) -> int:
        """Best-effort cancel helper for stale orders."""
        if self.config.dry_run or not order_ids:
            return 0
        if self.clob_client is None:
            self.logger.warning("Cannot cancel orders: CLOB client is not initialized")
            return 0

        canceled = 0
        for order_id in order_ids:
            if not order_id:
                continue
            try:
                self.clob_client.cancel(order_id)
                canceled += 1
                self.logger.info(f"  → Canceled stale order: {order_id}")
            except Exception as e:
                self.logger.warning(f"  → Failed to cancel order {order_id}: {e}")
        return canceled

    def place_limit_order(self, signal: TradeSignal, executable_price: Optional[float] = None) -> Optional[str]:
        """
        Place a limit order via the CLOB API.
        Returns order ID if successful, None otherwise.
        """
        limit_price = executable_price if executable_price is not None else signal.limit_price
        if self.config.dry_run:
            self.logger.info(
                f"[DRY RUN] Would place {signal.side} on '{signal.bucket_label}' "
                f"analysis_px={signal.limit_price:.3f} exec_px={limit_price:.3f} "
                f"for ${signal.size_dollars:.2f} (edge: {signal.edge_cents:.1f}¢)"
            )
            return "DRY_RUN_ORDER"

        try:
            from py_clob_client.clob_types import OrderArgs, OrderType

            if self.clob_client is None:
                self.logger.error("  → Order FAILED: CLOB client is not initialized")
                return None

            token_id = signal.token_id.strip()
            if not token_id:
                self.logger.error(f"  → Order FAILED: missing token_id for {signal.side}")
                return None

            if executable_price is None:
                limit_price = self.get_executable_buy_price(token_id, fallback_price=signal.limit_price)
            if limit_price <= 0:
                self.logger.error("  → Order FAILED: invalid executable limit price")
                return None

            if signal.size_dollars <= 0:
                self.logger.error("  → Order FAILED: invalid order size")
                return None

            self.logger.info(
                f"[LIVE] Placing {signal.side} on '{signal.bucket_label}' "
                f"analysis_px={signal.limit_price:.3f} exec_px={limit_price:.3f} "
                f"for ${signal.size_dollars:.2f} edge={signal.edge_cents:.1f}¢"
            )
            self.logger.info(
                f"  -> token={token_id} existing=${signal.current_exposure_dollars:.2f} "
                f"open=${signal.open_order_dollars:.2f} bucket_cap_left=${signal.remaining_bucket_capacity:.2f} "
                f"portfolio_cap_left=${signal.remaining_portfolio_capacity:.2f}"
            )

            order_args = OrderArgs(
                token_id=token_id,
                price=limit_price,
                size=signal.size_dollars / limit_price,
                side="BUY",
            )
            signed_order = self.clob_client.create_order(order_args)
            resp = self.clob_client.post_order(signed_order, OrderType.GTC)
            self.logger.info(f"  → Order response: {resp}")
            return resp.get("orderID") or resp.get("id")

        except Exception as e:
            self.logger.error(f"  → Order FAILED: {e}")
            return None

    def get_executable_buy_price(self, token_id: str, fallback_price: float = 0.0) -> float:
        """Best-effort live buy price using the order book, falling back safely."""
        book = self.get_orderbook(token_id)
        asks = book.get("asks") or [] if isinstance(book, dict) else []
        best_ask = self._best_book_price(asks, prefer_max=False)
        if best_ask > 0:
            return best_ask
        bids = book.get("bids") or [] if isinstance(book, dict) else []
        best_bid = self._best_book_price(bids, prefer_max=True)
        if best_bid > 0:
            return best_bid
        return fallback_price if fallback_price > 0 else 0.0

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

    def _required_no_edge(self, no_price: float) -> float:
        required_edge = self.config.min_no_edge_cents
        if no_price >= self.config.expensive_no_price_threshold:
            required_edge += self.config.expensive_no_extra_edge_cents
        return required_edge

    def _sizing_base_dollars(self) -> float:
        method = str(self.config.sizing_base_method or "bankroll").strip().lower()
        if method == "max_total_exposure":
            return max(self.config.max_total_exposure, 0.0)
        return max(self.config.bankroll_dollars, 0.0)

    def build_sizing_context(self, forecasts: list[WeatherForecast], days_out: int) -> SizingContext:
        if not forecasts:
            return SizingContext(days_out=max(days_out, 0), haircut=self.config.uncertainty_min_haircut)

        temps = [float(f.high_temp_f) for f in forecasts]
        spread = max(temps) - min(temps) if temps else 0.0
        now = datetime.now()
        ages = []
        for forecast in forecasts:
            try:
                retrieved_at = datetime.fromisoformat(str(forecast.retrieved_at).replace("Z", "+00:00"))
                if retrieved_at.tzinfo is not None:
                    retrieved_at = retrieved_at.astimezone().replace(tzinfo=None)
                ages.append(max((now - retrieved_at).total_seconds() / 3600.0, 0.0))
            except Exception:
                continue
        freshest_age_hours = min(ages) if ages else self.config.uncertainty_max_freshness_hours

        source_factor = min(len(forecasts) / max(self.config.uncertainty_target_source_count, 1), 1.0)
        spread_penalty = min(max(spread, 0.0) / max(self.config.uncertainty_spread_full_penalty_f, 0.001), 1.0)
        horizon_penalty = min(max(days_out, 0) / max(self.config.uncertainty_days_out_full_penalty, 1), 1.0)
        freshness_penalty = min(max(freshest_age_hours, 0.0) / max(self.config.uncertainty_max_freshness_hours, 0.001), 1.0)

        haircut = source_factor * (1.0 - 0.35 * spread_penalty) * (1.0 - 0.25 * horizon_penalty) * (1.0 - 0.20 * freshness_penalty)
        haircut = max(self.config.uncertainty_min_haircut, min(haircut, 1.0))
        return SizingContext(
            source_count=len(forecasts),
            forecast_spread_f=spread,
            days_out=max(days_out, 0),
            freshest_age_hours=freshest_age_hours,
            haircut=haircut,
        )

    def _shrink_probability_for_uncertainty(self, prob: float, sizing_context: Optional[SizingContext] = None) -> float:
        haircut = sizing_context.haircut if sizing_context else 1.0
        prob = min(max(prob, 0.0), 1.0)
        return 0.5 + ((prob - 0.5) * haircut)

    def build_signal_candidates(
        self,
        buckets: list[TemperatureBucket],
        our_probs: dict[str, float],
        portfolio_snapshot: Optional[PortfolioSnapshot] = None,
        sizing_context: Optional[SizingContext] = None,
    ) -> list[TradeSignal]:
        return self.generate_signals(
            buckets,
            our_probs,
            portfolio_snapshot=portfolio_snapshot,
            sizing_context=sizing_context,
        )

    def generate_signals(
        self,
        buckets: list[TemperatureBucket],
        our_probs: dict[str, float],
        portfolio_snapshot: Optional[PortfolioSnapshot] = None,
        return_decisions: bool = False,
        sizing_context: Optional[SizingContext] = None,
    ) -> Any:
        """Compare our probabilities to market prices and generate portfolio-aware trade signals."""
        candidates: list[TradeSignal] = []
        bucket_decisions: dict[str, BucketDecision] = {}
        portfolio_snapshot = portfolio_snapshot or PortfolioSnapshot(
            synced_at=datetime.utcnow().isoformat(),
            trading_address=None,
        )
        sizing_context = sizing_context or SizingContext()

        live_exposure_by_token = self._position_exposure_by_token(portfolio_snapshot)
        open_order_views = self._normalize_open_orders(portfolio_snapshot)
        open_order_exposure_by_token = self._open_order_exposure_by_token(portfolio_snapshot, open_order_views=open_order_views)

        for bucket in buckets:
            our_p = our_probs.get(bucket.label, 0)
            market_p = bucket.yes_price

            yes_edge = (our_p - market_p) * 100
            if (
                yes_edge >= self.config.min_edge_cents
                and bucket.yes_price >= self.config.min_yes_price
                and bucket.yes_price <= self.config.max_yes_price
                and bucket.token_id
            ):
                current_token_exposure = live_exposure_by_token.get(bucket.token_id, 0.0)
                open_token_exposure = open_order_exposure_by_token.get(bucket.token_id, 0.0)
                remaining_bucket_capacity = max(
                    self.config.max_position_per_bucket
                    - current_token_exposure
                    - open_token_exposure,
                    0.0,
                )
                remaining_portfolio_capacity = max(
                    available_portfolio_budget - sum(reserved_new_signal_exposure.values()),
                    0.0,
                )
                size = min(
                    self._kelly_size(our_p, bucket.yes_price, sizing_context=sizing_context),
                    remaining_bucket_capacity,
                    remaining_portfolio_capacity,
                )
                if size > 0:
                    signal = TradeSignal(
                        bucket_label=bucket.label,
                        side="BUY_YES",
                        limit_price=bucket.yes_price,
                        size_dollars=size,
                        edge_cents=yes_edge,
                        our_prob=our_p,
                        market_prob=market_p,
                        token_id=bucket.token_id,
                        yes_prob=our_p,
                        yes_market_prob=market_p,
                        yes_edge_cents=yes_edge,
                        no_prob=1 - our_p,
                        no_market_prob=bucket.no_price,
                        no_edge_cents=(1 - our_p - bucket.no_price) * 100,
                        event_slug=bucket.event_slug,
                        event_title=bucket.event_title,
                        market_date=bucket.market_date,
                        ranking_score=self._ranking_score(yes_edge, size, bucket.market_date),
                        current_exposure_dollars=current_token_exposure,
                        open_order_dollars=open_token_exposure,
                        remaining_bucket_capacity=remaining_bucket_capacity,
                        remaining_portfolio_capacity=remaining_portfolio_capacity,
                        uncertainty_haircut=sizing_context.haircut,
                        sizing_base_dollars=self._sizing_base_dollars(),
                    )
                    candidates.append(signal)
                    bucket_decisions[bucket.label] = BucketDecision(
                        bucket_label=bucket.label,
                        signal_side=signal.side,
                        would_have_traded=True,
                        action_probability=signal.our_prob,
                        action_market_probability=signal.market_prob,
                        side_aligned_edge_cents=signal.side_aligned_edge_cents,
                        reference_price=signal.limit_price,
                        size_dollars=signal.size_dollars,
                    )

            no_edge = (1 - our_p - bucket.no_price) * 100
            no_required_edge = self._required_no_edge(bucket.no_price)
            diag = self.last_probability_diagnostics.get(bucket.label)
            raw_yes_prob = diag.raw_probability if diag else our_p

            if bucket.no_price > self.config.max_no_price:
                self.logger.info(
                    f"Skipping BUY_NO {bucket.label}: no_price={bucket.no_price:.3f} exceeds max_no_price={self.config.max_no_price:.3f}"
                )
                continue
            if raw_yes_prob <= (1.0 - self.config.max_tail_no_prob):
                floor_note = " floor-hit" if diag and diag.floor_applied else ""
                self.logger.info(
                    f"Skipping BUY_NO {bucket.label}: modeled YES tail prob={raw_yes_prob:.4%} is too close to zero for a confident NO{floor_note}"
                )
                continue
            if (
                no_edge >= no_required_edge
                and bucket.no_price >= self.config.min_no_price
                and bucket.no_token_id
            ):
                current_token_exposure = live_exposure_by_token.get(bucket.no_token_id, 0.0)
                open_token_exposure = open_order_exposure_by_token.get(bucket.no_token_id, 0.0)
                remaining_bucket_capacity = max(
                    self.config.max_position_per_bucket
                    - current_token_exposure
                    - open_token_exposure,
                    0.0,
                )
                remaining_portfolio_capacity = max(
                    available_portfolio_budget - sum(reserved_new_signal_exposure.values()),
                    0.0,
                )
                size = min(
                    self._kelly_size(1 - our_p, bucket.no_price, sizing_context=sizing_context),
                    remaining_bucket_capacity,
                    remaining_portfolio_capacity,
                )
                if size > 0:
                    signal = TradeSignal(
                        bucket_label=bucket.label,
                        side="BUY_NO",
                        limit_price=bucket.no_price,
                        size_dollars=size,
                        edge_cents=no_edge,
                        our_prob=1 - our_p,
                        market_prob=bucket.no_price,
                        token_id=bucket.no_token_id,
                        yes_prob=our_p,
                        yes_market_prob=market_p,
                        yes_edge_cents=yes_edge,
                        no_prob=1 - our_p,
                        no_market_prob=bucket.no_price,
                        no_edge_cents=no_edge,
                        event_slug=bucket.event_slug,
                        event_title=bucket.event_title,
                        market_date=bucket.market_date,
                        ranking_score=self._ranking_score(no_edge, size, bucket.market_date),
                        current_exposure_dollars=current_token_exposure,
                        open_order_dollars=open_token_exposure,
                        remaining_bucket_capacity=remaining_bucket_capacity,
                        remaining_portfolio_capacity=remaining_portfolio_capacity,
                        uncertainty_haircut=sizing_context.haircut,
                        sizing_base_dollars=self._sizing_base_dollars(),
                    )
                    candidates.append(signal)
                    bucket_decisions[bucket.label] = BucketDecision(
                        bucket_label=bucket.label,
                        signal_side=signal.side,
                        would_have_traded=True,
                        action_probability=signal.our_prob,
                        action_market_probability=signal.market_prob,
                        side_aligned_edge_cents=signal.side_aligned_edge_cents,
                        reference_price=signal.limit_price,
                        size_dollars=signal.size_dollars,
                    )

        signals = self.allocate_signals(candidates, portfolio_snapshot=portfolio_snapshot)
        if return_decisions:
            return signals, bucket_decisions
        return signals

    def allocate_signals(
        self,
        candidates: list[TradeSignal],
        portfolio_snapshot: Optional[PortfolioSnapshot] = None,
    ) -> list[TradeSignal]:
        """Allocate across all candidate markets with per-event/date caps and round-robin diversification."""
        portfolio_snapshot = portfolio_snapshot or PortfolioSnapshot(
            synced_at=datetime.utcnow().isoformat(),
            trading_address=None,
        )
        if not candidates:
            return []

        open_order_views = self._normalize_open_orders(portfolio_snapshot)
        base_portfolio_exposure = self._portfolio_base_exposure(portfolio_snapshot)
        available_portfolio_budget = max(self.config.max_total_exposure - base_portfolio_exposure, 0.0)
        if available_portfolio_budget <= 0:
            self.logger.info(
                f"Portfolio risk budget exhausted: max=${self.config.max_total_exposure:.2f} | "
                f"live_marked_plus_open=${base_portfolio_exposure:.2f}"
            )
            return []

        event_budget_cap = min(
            available_portfolio_budget,
            max(self.config.max_total_exposure * self.config.max_new_event_exposure_pct, 0.0),
        )
        date_budget_cap = min(
            available_portfolio_budget,
            max(self.config.max_total_exposure * self.config.max_new_date_exposure_pct, 0.0),
        )

        grouped: dict[str, list[TradeSignal]] = {}
        for signal in candidates:
            group_key = signal.event_slug or signal.bucket_label
            grouped.setdefault(group_key, []).append(signal)

        for group_signals in grouped.values():
            group_signals.sort(key=lambda s: (s.ranking_score, s.edge_cents, s.size_dollars), reverse=True)

        ordered_group_keys = sorted(
            grouped,
            key=lambda key: grouped[key][0].ranking_score if grouped[key] else 0.0,
            reverse=True,
        )

        self.logger.info(
            f"Portfolio risk budget: max=${self.config.max_total_exposure:.2f} | "
            f"live_marked_plus_open=${base_portfolio_exposure:.2f} | available=${available_portfolio_budget:.2f} | "
            f"per_event_new_cap=${event_budget_cap:.2f} | per_date_new_cap=${date_budget_cap:.2f}"
        )

        selected: list[TradeSignal] = []
        reserved_total = 0.0
        reserved_by_token: dict[str, float] = {}
        reserved_by_event: dict[str, float] = {}
        reserved_by_date: dict[str, float] = {}

        while ordered_group_keys and reserved_total + 0.009 < available_portfolio_budget:
            progressed = False
            next_round: list[str] = []
            for group_key in ordered_group_keys:
                group_signals = grouped.get(group_key, [])
                if not group_signals:
                    continue
                signal = group_signals.pop(0)
                selected_signal = self._allocate_signal(
                    signal,
                    open_order_views=open_order_views,
                    available_portfolio_budget=available_portfolio_budget,
                    reserved_total=reserved_total,
                    reserved_by_token=reserved_by_token,
                    reserved_by_event=reserved_by_event,
                    reserved_by_date=reserved_by_date,
                    event_budget_cap=event_budget_cap,
                    date_budget_cap=date_budget_cap,
                )
                if selected_signal is not None:
                    selected.append(selected_signal)
                    reserved_size = selected_signal.size_dollars
                    reserved_total += reserved_size
                    reserved_by_token[selected_signal.token_id] = reserved_by_token.get(selected_signal.token_id, 0.0) + reserved_size
                    event_key = selected_signal.event_slug or group_key
                    reserved_by_event[event_key] = reserved_by_event.get(event_key, 0.0) + reserved_size
                    date_key = selected_signal.market_date or 'unknown-date'
                    reserved_by_date[date_key] = reserved_by_date.get(date_key, 0.0) + reserved_size
                    progressed = True
                if group_signals:
                    next_round.append(group_key)
            if not progressed:
                break
            ordered_group_keys = next_round

        total_new_exposure = sum(s.size_dollars for s in selected)
        self.logger.info(
            f"Generated {len(selected)} trade signals (${total_new_exposure:.2f} new exposure, "
            f"${base_portfolio_exposure + total_new_exposure:.2f} total booked if filled)"
        )
        return selected

    def _allocate_signal(
        self,
        signal: TradeSignal,
        open_order_views: dict[tuple[str, str], OpenOrderView],
        available_portfolio_budget: float,
        reserved_total: float,
        reserved_by_token: dict[str, float],
        reserved_by_event: dict[str, float],
        reserved_by_date: dict[str, float],
        event_budget_cap: float,
        date_budget_cap: float,
    ) -> Optional[TradeSignal]:
        key = (signal.token_id, "BUY")
        view = open_order_views.get(key, OpenOrderView(token_id=signal.token_id, side="BUY"))
        stale_reason = self._stale_reason(signal, view, signal.limit_price)
        if stale_reason and view.reserved_notional > 0:
            self.logger.info(f"Stale-order candidate for {signal.side} {signal.bucket_label}: reserved=${view.reserved_notional:.2f} reason={stale_reason}")
        if self._is_duplicate_order(signal, view.reserved_notional, view.best_price):
            self.logger.info(f"Duplicate-order suppression for {signal.side} {signal.bucket_label}: open=${view.reserved_notional:.2f} best_px={view.best_price:.3f}")
            return None

        event_key = signal.event_slug or signal.event_title or signal.bucket_label
        date_key = signal.market_date or "unknown-date"
        needed_delta = max(
            self.config.max_position_per_bucket
            - signal.current_exposure_dollars
            - signal.open_order_dollars
            - reserved_by_token.get(signal.token_id, 0.0),
            0.0,
        )
        event_left = max(event_budget_cap - reserved_by_event.get(event_key, 0.0), 0.0)
        date_left = max(date_budget_cap - reserved_by_date.get(date_key, 0.0), 0.0)
        portfolio_left = max(available_portfolio_budget - reserved_total, 0.0)

        signal.size_dollars = min(signal.size_dollars, needed_delta, event_left, date_left, portfolio_left)
        signal.remaining_portfolio_capacity = portfolio_left
        if signal.size_dollars <= 0:
            return None
        return signal

    def _ranking_score(self, edge_cents: float, size_dollars: float, market_date: str) -> float:
        date_bonus = 0.0
        if market_date:
            try:
                target = datetime.strptime(market_date, "%Y-%m-%d").date()
                days_out = max((target - datetime.now().date()).days, 0)
                date_bonus = max(7 - days_out, 0) * 0.01
            except ValueError:
                pass
        return round(edge_cents + (size_dollars * 0.001) + date_bonus, 6)

    def _normalize_open_orders(self, portfolio_snapshot: PortfolioSnapshot) -> dict[tuple[str, str], OpenOrderView]:
        views: dict[tuple[str, str], OpenOrderView] = {}
        for order in portfolio_snapshot.open_orders:
            token_id = str(
                order.get("asset_id")
                or order.get("assetId")
                or order.get("token_id")
                or order.get("tokenId")
                or ""
            ).strip()
            if not token_id:
                continue

            side = str(order.get("side") or "BUY").upper()
            key = (token_id, side)
            view = views.setdefault(key, OpenOrderView(token_id=token_id, side=side))

            remaining_size = self._order_remaining_size(order)
            price = self._order_limit_price(order)
            reserved = remaining_size * price if remaining_size > 0 and price > 0 else 0.0
            order_id = str(order.get("id") or order.get("orderID") or order.get("order_id") or "").strip()

            if order_id:
                view.order_ids.append(order_id)
            prior_size = view.remaining_size
            view.remaining_size += remaining_size
            view.reserved_notional += reserved
            if price > 0:
                view.best_price = price if view.best_price <= 0 else min(view.best_price, price)
                if view.remaining_size > 0:
                    view.avg_price = ((view.avg_price * prior_size) + (price * remaining_size)) / view.remaining_size if prior_size > 0 else price

            ts = self._order_timestamp(order)
            if ts is not None:
                view.oldest_ts = ts if view.oldest_ts is None else min(view.oldest_ts, ts)
                view.newest_ts = ts if view.newest_ts is None else max(view.newest_ts, ts)

        return views

    def _is_duplicate_order(self, signal: TradeSignal, existing_notional: float, best_price: float) -> bool:
        if existing_notional + 0.01 < signal.size_dollars:
            return False
        if best_price <= 0:
            return True
        return abs(best_price - signal.limit_price) <= self.config.duplicate_price_tolerance

    def _stale_reason(self, signal: TradeSignal, view: OpenOrderView, executable_price: float) -> Optional[str]:
        if not view.order_ids:
            return None
        if executable_price > 0 and view.best_price > 0 and abs(executable_price - view.best_price) > self.config.stale_order_price_tolerance:
            return f"price moved from {view.best_price:.3f} to {executable_price:.3f}"
        if view.oldest_ts is not None and (datetime.utcnow().timestamp() - view.oldest_ts) > self.config.stale_order_max_age_seconds:
            return "order age exceeded threshold"
        return None

    def _order_remaining_size(self, order: dict[str, Any]) -> float:
        return self._to_float(order.get("remaining_size") or order.get("remainingSize") or order.get("size") or order.get("original_size") or order.get("originalSize"))

    def _order_limit_price(self, order: dict[str, Any]) -> float:
        return self._to_float(order.get("price") or order.get("initial_price") or order.get("initialPrice"))

    def _order_timestamp(self, order: dict[str, Any]) -> Optional[float]:
        raw = order.get("created_at") or order.get("createdAt") or order.get("timestamp")
        if raw in (None, ""):
            return None
        if isinstance(raw, (int, float)):
            return float(raw) / 1000.0 if raw > 1e12 else float(raw)
        s = str(raw).strip().replace('Z', '+00:00')
        try:
            return datetime.fromisoformat(s).timestamp()
        except Exception:
            return None

    def _to_float(self, value: Any) -> float:
        try:
            if value is None or value == "":
                return 0.0
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _position_exposure_by_token(self, portfolio_snapshot: PortfolioSnapshot) -> dict[str, float]:
        exposures: dict[str, float] = {}
        for pos in portfolio_snapshot.positions:
            if not pos.token_id:
                continue
            exposure = self._position_live_exposure(pos)
            if exposure <= 0:
                continue
            exposures[pos.token_id] = exposures.get(pos.token_id, 0.0) + exposure
        return exposures

    def _open_order_exposure_by_token(self, portfolio_snapshot: PortfolioSnapshot, open_order_views: Optional[dict[tuple[str, str], OpenOrderView]] = None) -> dict[str, float]:
        exposures: dict[str, float] = {}
        views = open_order_views if open_order_views is not None else self._normalize_open_orders(portfolio_snapshot)
        for (token_id, _side), view in views.items():
            if view.reserved_notional <= 0:
                continue
            exposures[token_id] = exposures.get(token_id, 0.0) + view.reserved_notional
        return exposures

    def _portfolio_base_exposure(self, portfolio_snapshot: PortfolioSnapshot) -> float:
        live_position_value = sum(self._position_live_exposure(p) for p in portfolio_snapshot.positions)
        open_order_notional = sum(self._order_notional(o) for o in portfolio_snapshot.open_orders)
        return round(live_position_value + open_order_notional, 2)

    def _position_live_exposure(self, pos: LivePosition) -> float:
        """Use current marked/live value for risk, never historical gross trade notional."""
        if pos.market_value and pos.market_value > 0:
            return round(pos.market_value, 2)
        if pos.current_price and pos.current_price > 0 and pos.size > 0:
            return round(pos.current_price * pos.size, 2)
        if pos.average_price and pos.average_price > 0 and pos.size > 0:
            return round(pos.average_price * pos.size, 2)
        return 0.0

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

    def _kelly_size(self, prob: float, price: float, sizing_context: Optional[SizingContext] = None) -> float:
        """
        Portfolio-level half-Kelly position sizing.
        Kelly fraction = (bp - q) / b where b = (1/price - 1), p = prob, q = 1-p
        We size against one explicit sizing base and cap by portfolio/bucket constraints upstream.
        An uncertainty haircut shrinks probabilities toward 50/50 before Kelly sizing.
        """
        if price <= 0 or price >= 1:
            return 0
        adjusted_prob = self._shrink_probability_for_uncertainty(prob, sizing_context)
        b = (1.0 / price) - 1.0  # Odds
        q = 1.0 - adjusted_prob
        kelly = (b * adjusted_prob - q) / b
        half_kelly = max(kelly / 2.0, 0)
        sizing_base = self._sizing_base_dollars()
        return half_kelly * sizing_base

    def reprice_signal_for_execution(self, signal: TradeSignal, executable_price: float) -> tuple[Optional[TradeSignal], str]:
        """Recompute edge and size at the live executable price before order submission."""
        if executable_price <= 0 or executable_price >= 1:
            return None, f"invalid executable price {executable_price:.3f}"

        repriced_edge_cents = (signal.our_prob - executable_price) * 100
        if repriced_edge_cents < self.config.min_edge_cents:
            return None, f"edge fell below threshold ({repriced_edge_cents:.1f}¢ < {self.config.min_edge_cents:.1f}¢)"

        repriced_size = min(
            self._kelly_size(signal.our_prob, executable_price, sizing_context=SizingContext(haircut=signal.uncertainty_haircut)),
            signal.remaining_bucket_capacity,
            signal.remaining_portfolio_capacity,
        )
        if repriced_size <= 0:
            return None, "repriced size fell to $0.00"

        adjusted = TradeSignal(
            bucket_label=signal.bucket_label,
            side=signal.side,
            limit_price=signal.limit_price,
            size_dollars=min(signal.size_dollars, repriced_size),
            edge_cents=repriced_edge_cents,
            our_prob=signal.our_prob,
            market_prob=executable_price,
            token_id=signal.token_id,
            current_exposure_dollars=signal.current_exposure_dollars,
            open_order_dollars=signal.open_order_dollars,
            remaining_bucket_capacity=signal.remaining_bucket_capacity,
            remaining_portfolio_capacity=signal.remaining_portfolio_capacity,
            uncertainty_haircut=signal.uncertainty_haircut,
            sizing_base_dollars=signal.sizing_base_dollars,
        )
        return adjusted, "ok"

    def reprice_signal_for_execution(self, signal: TradeSignal, executable_price: float) -> tuple[Optional[TradeSignal], str]:
        """Recompute edge and size at the live executable price before order submission."""
        if executable_price <= 0 or executable_price >= 1:
            return None, f"invalid executable price {executable_price:.3f}"

        repriced_edge_cents = (signal.our_prob - executable_price) * 100
        if repriced_edge_cents < self.config.min_edge_cents:
            return None, (
                f"edge fell below threshold ({repriced_edge_cents:.1f}¢ < {self.config.min_edge_cents:.1f}¢)"
            )

        repriced_size = min(
            self._kelly_size(signal.our_prob, executable_price),
            signal.remaining_bucket_capacity,
            signal.remaining_portfolio_capacity,
        )
        if repriced_size <= 0:
            return None, "repriced size fell to $0.00"

        adjusted = TradeSignal(
            bucket_label=signal.bucket_label,
            side=signal.side,
            limit_price=signal.limit_price,
            size_dollars=min(signal.size_dollars, repriced_size),
            edge_cents=repriced_edge_cents,
            our_prob=signal.our_prob,
            market_prob=executable_price,
            token_id=signal.token_id,
            current_exposure_dollars=signal.current_exposure_dollars,
            open_order_dollars=signal.open_order_dollars,
            remaining_bucket_capacity=signal.remaining_bucket_capacity,
            remaining_portfolio_capacity=signal.remaining_portfolio_capacity,
        )
        return adjusted, "ok"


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
        self._forecast_cache: dict[str, list[WeatherForecast]] = {}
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

        live_marked_value = round(sum(self.trading._position_live_exposure(p) for p in snapshot.positions), 2)
        self.logger.info(
            f"Live state sync ({context}): positions={len(snapshot.positions)} "
            f"open_orders={len(snapshot.open_orders)} "
            f"position_value=${snapshot.total_position_value:.2f} "
            f"live_risk_value=${live_marked_value:.2f} "
            f"cost_basis=${snapshot.total_position_notional:.2f} "
            f"open_order_notional=${snapshot.total_open_order_notional:.2f}"
        )
        if snapshot.trading_address:
            self.logger.info(f"Trading address: {snapshot.trading_address}")
        if snapshot.cash_balance is not None or snapshot.account_positions_value is not None or snapshot.account_equity is not None:
            self.logger.info(
                f"Account snapshot ({context}): cash_balance=${(snapshot.cash_balance or 0.0):.2f} "
                f"positions_value=${(snapshot.account_positions_value or 0.0):.2f} "
                f"equity=${(snapshot.account_equity or 0.0):.2f}"
            )

        self.paper_logger.log_account_snapshot(snapshot, live_marked_value)

        if snapshot.sync_warnings:
            self.logger.warning("Live state sync warnings: " + "; ".join(snapshot.sync_warnings))

        for pos in snapshot.positions[:10]:
            label = pos.title or pos.outcome or pos.market or pos.token_id
            self.logger.info(
                f"  POSITION {label} | token={pos.token_id} | size={pos.size:.4f} "
                f"| avg={pos.average_price:.4f} | px={pos.current_price:.4f} "
                f"| value=${pos.market_value:.2f} | cost=${pos.notional:.2f}"
            )
        if len(snapshot.positions) > 10:
            self.logger.info(f"  ... and {len(snapshot.positions) - 10} more live positions")

        return snapshot

    def _extract_market_date(self, market: dict[str, Any]) -> Optional[datetime.date]:
        """Best-effort extraction of the actual market date for a discovered event."""
        end_date_str = str(market.get("endDate", "") or "")
        if end_date_str:
            try:
                return datetime.strptime(end_date_str[:10], "%Y-%m-%d").date()
            except ValueError:
                pass

        slug = str(market.get("event_slug", "") or "")
        match = re.search(r"on-([a-z]+)-(\d{1,2})-(\d{4})$", slug)
        if match:
            month_name, day, year = match.groups()
            try:
                return datetime.strptime(
                    f"{month_name.title()} {int(day)} {year}",
                    "%B %d %Y",
                ).date()
            except ValueError:
                pass

        return None

    def _get_forecasts_for_date(self, target_date: str) -> list[WeatherForecast]:
        """Fetch forecasts once per date and reuse them across fallback markets."""
        cached = self._forecast_cache.get(target_date)
        if cached is not None:
            self.logger.info(
                f"Using cached weather forecasts for {target_date} ({len(cached)} source(s))"
            )
            return cached

        forecasts = self.weather.get_all_forecasts(target_date)
        self._forecast_cache[target_date] = forecasts
        return forecasts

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
                        resolved_at = ?,
                        resolved_trade_outcome = CASE
                            WHEN signal_side = 'BUY_YES' AND bucket_label = ? THEN 'WIN'
                            WHEN signal_side = 'BUY_NO' AND bucket_label <> ? THEN 'WIN'
                            WHEN signal_side IN ('BUY_YES', 'BUY_NO') THEN 'LOSS'
                            ELSE resolved_trade_outcome
                        END,
                        resolved_pnl_dollars = CASE
                            WHEN signal_side = 'BUY_YES' AND bucket_label = ? AND COALESCE(reference_price, limit_price, 0) > 0 AND COALESCE(size_dollars, 0) > 0 THEN (size_dollars / COALESCE(reference_price, limit_price)) - size_dollars
                            WHEN signal_side = 'BUY_NO' AND bucket_label <> ? AND COALESCE(reference_price, limit_price, 0) > 0 AND COALESCE(size_dollars, 0) > 0 THEN (size_dollars / COALESCE(reference_price, limit_price)) - size_dollars
                            WHEN signal_side IN ('BUY_YES', 'BUY_NO') AND COALESCE(size_dollars, 0) > 0 THEN -size_dollars
                            ELSE resolved_pnl_dollars
                        END,
                        resolved_roi = CASE
                            WHEN signal_side = 'BUY_YES' AND bucket_label = ? AND COALESCE(reference_price, limit_price, 0) > 0 THEN (1.0 / COALESCE(reference_price, limit_price)) - 1.0
                            WHEN signal_side = 'BUY_NO' AND bucket_label <> ? AND COALESCE(reference_price, limit_price, 0) > 0 THEN (1.0 / COALESCE(reference_price, limit_price)) - 1.0
                            WHEN signal_side IN ('BUY_YES', 'BUY_NO') THEN -1.0
                            ELSE resolved_roi
                        END
                    WHERE would_have_traded = 1
                      AND resolved_outcome IS NULL
                      AND target_date = ?
                    """,
                    (winner, resolved_at, winner, winner, winner, winner, winner, winner, target_date),
                )
                conn.commit()

            self.logger.info(
                f"Resolved past trades for {target_date}: winner={winner}"
            )

    def run_cycle(self, target_date: Optional[str] = None):
        """Run one full analysis + trading cycle."""
        self.logger.info("=" * 60)
        self.logger.info(f"Starting trading cycle at {datetime.now().isoformat()}")

        if not self.config.dry_run:
            self.polymarket._reinit_clob_client()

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

        # 2. Pull weather forecasts for the intended target date first.
        # Nearby fallback markets may still map to different dates and will be
        # re-fetched / re-used from cache per discovered event date below.
        initial_forecasts = self._get_forecasts_for_date(target_date)
        if not initial_forecasts:
            self.logger.error("No forecasts retrieved for the intended target date. Skipping cycle.")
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

            market_date = self._extract_market_date(market)
            if market_date and market_date < today:
                self.logger.info(f"Skipping past market: {slug} (market_date={market_date.isoformat()})")
                continue

            market_date_str = market_date.isoformat() if market_date else target_date
            market_days_out = (market_date - today).days if market_date else days_out
            if market_date is None:
                self.logger.warning(
                    f"Unable to resolve discovered market date for {slug}; "
                    f"falling back to intended target date {target_date}"
                )

            self.logger.info(
                f"\nAnalyzing: {question} | intended_target_date={target_date} "
                f"| discovered_market_date={market_date_str} | days_out={market_days_out}"
            )

            forecasts = self._get_forecasts_for_date(market_date_str)
            if not forecasts:
                self.logger.warning(
                    f"No forecasts available for discovered market date {market_date_str}; skipping {slug}"
                )
                continue

            # 5. Get bucket structure and prices
            buckets = self.polymarket.get_market_buckets(slug)
            if not buckets:
                continue

            # 6. Compute our probability distribution
            our_probs = self.probability.compute_probabilities(
                forecasts, buckets, market_days_out
            )

            # 7. Display analysis
            self._display_analysis(buckets, our_probs)

            sizing_context = self.trading.build_sizing_context(forecasts, days_out)
            self.logger.info(
                f"Sizing context: base_method={self.config.sizing_base_method} | base=${self.trading._sizing_base_dollars():.2f} | "
                f"haircut={sizing_context.haircut:.3f} | sources={sizing_context.source_count} | "
                f"spread={sizing_context.forecast_spread_f:.1f}°F | freshest_age_hours={sizing_context.freshest_age_hours:.1f}"
            )

            # 8. Generate trade signals
            signals, bucket_decisions = self.trading.generate_signals(
                buckets,
                our_probs,
                portfolio_snapshot=self.portfolio_snapshot,
                return_decisions=True,
                sizing_context=sizing_context,
            )

            # 9. Capture executable prices for replay/reporting before logging
            for signal in signals:
                executable_price = self.polymarket.get_executable_buy_price(signal.token_id, fallback_price=signal.limit_price)
                signal.executable_price = executable_price if executable_price > 0 else signal.limit_price
                if signal.bucket_label in bucket_decisions:
                    bucket_decisions[signal.bucket_label].executable_price = signal.executable_price

            # 10. Log every bucket from this cycle to SQLite
            discovered_market_date = self._market_date_from_slug(slug) or target_date
            self.paper_logger.log_cycle(
                target_date=target_date,
                discovered_market_date=market_date_str,
                market_question=question,
                buckets=buckets,
                our_probs=our_probs,
                signals=signals,
                bucket_decisions=bucket_decisions,
            )

            # 11. Execute trades
            open_order_views = self.trading._normalize_open_orders(self.portfolio_snapshot)
            for signal in signals:
                self._display_signal(signal)
                # Use executable price captured in step 9 (already fetched from order book)
                executable_price = signal.executable_price or signal.limit_price
                # Check for stale existing orders and cancel them
                existing_view = open_order_views.get((signal.token_id, "BUY"))
                if existing_view:
                    stale_reason = self.trading._stale_reason(signal, existing_view, executable_price)
                    if stale_reason and existing_view.order_ids:
                        self.logger.info(f"Cancel/reprice before new order for {signal.bucket_label}: {stale_reason}")
                        canceled = self.polymarket.cancel_orders(existing_view.order_ids)
                        if canceled:
                            self.portfolio_snapshot = self.refresh_live_state(strict=False, context="post-cancel")
                            open_order_views = self.trading._normalize_open_orders(self.portfolio_snapshot)
                repriced_signal, reprice_status = self.trading.reprice_signal_for_execution(signal, executable_price)
                if repriced_signal is None:
                    self.logger.info(
                        f"Drop after repricing {signal.side} {signal.bucket_label}: "
                        f"analysis_px={signal.limit_price:.3f} exec_px={executable_price:.3f} | {reprice_status}"
                    )
                    continue
                if repriced_signal.size_dollars + 0.01 < signal.size_dollars:
                    self.logger.info(
                        f"Shrink after repricing {signal.side} {signal.bucket_label}: "
                        f"analysis_px={signal.limit_price:.3f} exec_px={executable_price:.3f} | "
                        f"size ${signal.size_dollars:.2f} -> ${repriced_signal.size_dollars:.2f} | "
                        f"edge {signal.edge_cents:.1f}¢ -> {repriced_signal.edge_cents:.1f}¢"
                    )
                elif abs(executable_price - signal.limit_price) > 1e-9 or abs(repriced_signal.edge_cents - signal.edge_cents) > 1e-9:
                    self.logger.info(
                        f"Repriced {signal.side} {signal.bucket_label}: "
                        f"analysis_px={signal.limit_price:.3f} exec_px={executable_price:.3f} | "
                        f"edge {signal.edge_cents:.1f}¢ -> {repriced_signal.edge_cents:.1f}¢"
                    )
                order_id = self.polymarket.place_limit_order(repriced_signal, executable_price=executable_price)
                if order_id:
                    self.logger.info(f"  → Order placed: {order_id}")
                    self.portfolio_snapshot = self.refresh_live_state(strict=False, context="post-order")
                    open_order_views = self.trading._normalize_open_orders(self.portfolio_snapshot)

    def _market_date_from_slug(self, slug: str) -> Optional[str]:
        m = re.search(r"on-(\d{4}-\d{2}-\d{2})$", slug or "")
        return m.group(1) if m else None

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
            f"Our P: {signal.our_prob:.1%} | Market P: {signal.market_prob:.1%} | "
            f"Existing: ${signal.current_exposure_dollars:.2f} | Open: ${signal.open_order_dollars:.2f}"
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
    parser.add_argument("--max-position", type=float, default=20.0,
                        help="Max $ per bucket (default: 20)")
    parser.add_argument("--bankroll", type=float, default=float(os.getenv("BANKROLL_DOLLARS", "120")),
                        help="Portfolio bankroll used for half-Kelly sizing (default: env BANKROLL_DOLLARS or 120)")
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
        bankroll_dollars=args.bankroll,
        sizing_base_method=os.getenv("SIZING_BASE_METHOD", "bankroll"),
        accuweather_api_key=os.getenv("ACCUWEATHER_API_KEY", ""),
        openweathermap_api_key=os.getenv("OPENWEATHERMAP_API_KEY", ""),
        data_api_host=os.getenv("POLYMARKET_DATA_API_HOST", "https://data-api.polymarket.com"),
        polymarket_api_key=os.getenv("POLYMARKET_API_KEY", ""),
        polymarket_api_secret=os.getenv("POLYMARKET_API_SECRET", ""),
        polymarket_api_passphrase=os.getenv("POLYMARKET_API_PASSPHRASE", ""),
        polymarket_private_key=os.getenv("POLYMARKET_PRIVATE_KEY", ""),
        polymarket_signature_type=int(os.getenv("POLYMARKET_SIGNATURE_TYPE", "1")),
        polymarket_funder=os.getenv("POLYMARKET_FUNDER", ""),
        require_live_positions_source=os.getenv("REQUIRE_LIVE_POSITIONS_SOURCE", "true").lower() == "true",
        live_position_discrepancy_abs_usd=float(os.getenv("LIVE_POSITION_DISCREPANCY_ABS_USD", "1.0")),
        live_position_discrepancy_pct=float(os.getenv("LIVE_POSITION_DISCREPANCY_PCT", "0.10")),
        forecast_cache_ttl_seconds=int(os.getenv("FORECAST_CACHE_TTL_SECONDS", "7200")),
        weather_alert_cooldown_seconds=int(os.getenv("WEATHER_ALERT_COOLDOWN_SECONDS", "1800")),
        uncertainty_min_std=float(os.getenv("UNCERTAINTY_MIN_STD", "1.75")),
        uncertainty_spread_threshold_f=float(os.getenv("UNCERTAINTY_SPREAD_THRESHOLD_F", "2.0")),
        uncertainty_spread_penalty_per_f=float(os.getenv("UNCERTAINTY_SPREAD_PENALTY_PER_F", "0.18")),
        uncertainty_staleness_penalty_per_hour=float(os.getenv("UNCERTAINTY_STALENESS_PENALTY_PER_HOUR", "0.12")),
        uncertainty_low_source_penalty=float(os.getenv("UNCERTAINTY_LOW_SOURCE_PENALTY", "0.35")),
        uncertainty_weight_concentration_penalty=float(os.getenv("UNCERTAINTY_WEIGHT_CONCENTRATION_PENALTY", "0.25")),
    )

    if config.dry_run:
        logging.getLogger().info("🔒 DRY RUN MODE — no real trades will be placed")
    else:
        logging.getLogger().info("🔴 LIVE TRADING MODE — real money at risk!")
        required_live = {
            "POLYMARKET_PRIVATE_KEY": config.polymarket_private_key,
            "POLYMARKET_FUNDER": config.polymarket_funder,
        }
        missing = [k for k, v in required_live.items() if not str(v).strip()]
        if missing:
            raise RuntimeError(f"Live startup preflight failed: missing required settings: {', '.join(missing)}")

    logging.getLogger().info(
        "Effective risk config: "
        f"min_edge_cents={config.min_edge_cents} | "
        f"bankroll_dollars=${config.bankroll_dollars:.2f} | "
        f"sizing_base_method={config.sizing_base_method} | "
        f"require_live_positions_source={config.require_live_positions_source} | "
        f"max_position_per_bucket=${config.max_position_per_bucket:.2f} | "
        f"max_total_exposure=${config.max_total_exposure:.2f} | "
        f"min_yes_price={config.min_yes_price:.3f} | "
        f"max_yes_price={config.max_yes_price:.3f} | "
        f"min_no_price={config.min_no_price:.3f}"
    )

    bot = WeatherTradingBot(config)

    if args.once:
        bot.run_cycle(target_date=args.date)
    else:
        bot.run_loop()


if __name__ == "__main__":
    main()
