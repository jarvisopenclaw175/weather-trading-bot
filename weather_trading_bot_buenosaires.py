"""
Polymarket Weather Trading Bot — Buenos Aires, Argentina
=========================================================
Clone of weather_trading_bot_nyc.py reconfigured for Buenos Aires temperature markets.

Resolution source: Ministro Pistarini Intl Airport (SAEZ/EZE), Wunderground.
Coordinates: -34.8222° S, -58.5358° W (EZE)
Temperature unit: CELSIUS — Buenos Aires Polymarket markets resolve in °C.
  Do NOT convert to Fahrenheit internally. All probability modelling is in °C.
Bucket width: 1°C (Polymarket uses 1-degree Celsius buckets for this city)

Weather sources:
  1. Open-Meteo ECMWF (free, no key, global) — primary, celsius output
  2. Open-Meteo BOM  (free, no key, Bureau of Meteorology Southern Hemisphere
     model) — replaces NWS which is US-only. Provides a genuine second
     independent model opinion without any API key requirement.
  3. AccuWeather (optional, key via ACCUWEATHER_API_KEY +
     ACCUWEATHER_LOCATION_KEY_BUENOSAIRES env var)
  4. OpenWeatherMap (optional, key via OPENWEATHERMAP_API_KEY env var,
     metric units so output is already °C)

NWS SUBSTITUTION NOTE:
  NWS (api.weather.gov) only covers US territories and will return HTTP 404
  for any non-US coordinates. It is completely absent from this bot.
  The two Open-Meteo calls (different underlying models) serve the same
  ensemble-diversity purpose that NWS provided for NYC.

Differences from NYC bot:
  - Coordinates      → EZE airport (-34.8222, -58.5358)
  - Temperature unit → Celsius throughout (Open-Meteo, OWM metric, parsing)
  - NWS              → replaced by second Open-Meteo call (BOM model)
  - Forecast std dev → recalibrated to °C (2.5°F≈1.4°C, 3.5°F≈1.9°C, 5°F≈2.8°C)
  - Slug prefix      → highest-temperature-in-buenos-aires-on-
  - Bucket parser    → strips °C instead of °F; 1-degree buckets
  - SQLite DB        → paper_trading_buenosaires.db
  - Logger names     → include -BuenosAires suffix
  - AccuWeather key  → ACCUWEATHER_LOCATION_KEY_BUENOSAIRES env var

DO NOT MODIFY weather_trading_bot_nyc.py — it is the NYC source of truth.
"""

import os
import time
import logging
import argparse
import sqlite3
import requests
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import Optional
from scipy.stats import norm


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

@dataclass
class BotConfig:
    """All tunable parameters for the Buenos Aires bot."""

    # --- Polymarket connection ---
    clob_host: str = "https://clob.polymarket.com"
    gamma_host: str = "https://gamma-api.polymarket.com"
    chain_id: int = 137  # Polygon

    # --- Weather APIs ---
    accuweather_api_key: str = ""
    accuweather_location_key: str = ""   # ACCUWEATHER_LOCATION_KEY_BUENOSAIRES
    openweathermap_api_key: str = ""

    # Ministro Pistarini Intl Airport (EZE) — Polymarket resolution station
    city_lat: float = -34.8222
    city_lon: float = -58.5358
    city_timezone: str = "America/Argentina/Buenos_Aires"

    # --- Trading parameters ---
    min_edge_cents: float = 4.0
    max_position_per_bucket: float = 20.0
    max_total_exposure: float = 120.0
    min_yes_price: float = 0.03
    max_yes_price: float = 0.85
    min_no_price: float = 0.70

    # --- Probability model — calibrated in °C ---
    # Derived from NYC °F values: 2.5°F≈1.4°C, 3.5°F≈1.9°C, 5.0°F≈2.8°C
    forecast_std_1day: float = 1.4
    forecast_std_2day: float = 1.9
    forecast_std_3day: float = 2.8

    # --- Scheduling ---
    poll_interval_seconds: int = 1800

    # --- City identity ---
    city_slug_prefix: str = "highest-temperature-in-buenos-aires-on-"
    city_display_name: str = "Buenos Aires"

    # --- Storage ---
    db_file: str = "paper_trading_buenosaires.db"

    # --- Risk ---
    dry_run: bool = True


# ─────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────

@dataclass
class WeatherForecast:
    source: str
    target_date: str
    high_temp_f: float      # Named high_temp_f for interface consistency but
                            # stores °C for Buenos Aires. The field name is a
                            # legacy from the NYC bot; the value is always in
                            # the city's native resolution unit.
    retrieved_at: str
    confidence: float = 1.0

@dataclass
class TemperatureBucket:
    label: str
    low_f: float            # °C for Buenos Aires (same naming convention)
    high_f: float
    token_id: str
    yes_price: float
    no_price: float
    volume: float

@dataclass
class TradeSignal:
    bucket_label: str
    side: str
    limit_price: float
    size_dollars: float
    edge_cents: float
    our_prob: float
    market_prob: float
    token_id: str


# ─────────────────────────────────────────────
# Paper Trade Logger
# ─────────────────────────────────────────────

class PaperTradeLogger:
    """Append-only SQLite log of every analysis cycle."""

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
        size_dollars        REAL
    );
    """

    INSERT_SQL = """
    INSERT INTO trade_cycles (
        timestamp, target_date, market_question, bucket_label,
        our_probability, market_probability, edge_cents,
        side, would_have_traded, limit_price, size_dollars
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.logger = logging.getLogger("PaperTradeLogger-BuenosAires")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(self.CREATE_TABLE_SQL)
            conn.commit()
        self.logger.info(f"Paper trade log: {self.db_path}")

    def log_cycle(self, target_date, market_question, buckets, our_probs, signals):
        timestamp = datetime.utcnow().isoformat()
        signal_map = {s.bucket_label: s for s in signals}
        rows = []
        for bucket in buckets:
            our_p    = our_probs.get(bucket.label, 0.0)
            market_p = bucket.yes_price
            edge     = (our_p - market_p) * 100
            sig = signal_map.get(bucket.label)
            if sig:
                side, would, lim, size = sig.side, 1, sig.limit_price, sig.size_dollars
            else:
                side, would, lim, size = "NO_SIGNAL", 0, None, None
            rows.append((timestamp, target_date, market_question, bucket.label,
                         round(our_p, 6), round(market_p, 6), round(edge, 4),
                         side, would, lim, size))
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(self.INSERT_SQL, rows)
            conn.commit()
        traded = sum(1 for r in rows if r[8])
        self.logger.info(f"Logged {len(rows)} buckets ({traded} would-have-traded)")


# ─────────────────────────────────────────────
# Weather Aggregator — Buenos Aires
# ─────────────────────────────────────────────

class WeatherAggregator:
    """
    Pulls °C forecasts for Buenos Aires.

    Source 1: Open-Meteo (ECMWF model) — primary, global, no key needed.
    Source 2: Open-Meteo (BOM model)   — replaces NWS (US-only).
              Bureau of Meteorology has excellent Southern Hemisphere coverage.
              Using a different model parameter gives genuine model diversity.
    Source 3: AccuWeather              — optional, requires API key + location key.
    Source 4: OpenWeatherMap           — optional, metric units → native °C.
    """

    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("WeatherAggregator-BuenosAires")

    def get_all_forecasts(self, target_date: str) -> list[WeatherForecast]:
        forecasts = []

        # Source 1: Open-Meteo ECMWF (primary)
        f = self._fetch_open_meteo_ecmwf(target_date)
        if f:
            forecasts.append(f)

        # Source 2: Open-Meteo BOM (NWS substitute for Southern Hemisphere)
        f = self._fetch_open_meteo_bom(target_date)
        if f:
            forecasts.append(f)

        # Source 3: AccuWeather (optional)
        if self.config.accuweather_api_key and self.config.accuweather_location_key:
            f = self._fetch_accuweather(target_date)
            if f:
                forecasts.append(f)

        # Source 4: OpenWeatherMap (optional)
        if self.config.openweathermap_api_key:
            f = self._fetch_openweathermap(target_date)
            if f:
                forecasts.append(f)

        self.logger.info(f"Retrieved {len(forecasts)} forecasts for {target_date}")
        for fc in forecasts:
            self.logger.info(
                f"  {fc.source}: {fc.high_temp_f:.1f}°C (confidence: {fc.confidence})")
        return forecasts

    def _fetch_open_meteo_ecmwf(self, target_date: str) -> Optional[WeatherForecast]:
        """
        Open-Meteo with ECMWF IFS model — global, high quality, primary source.
        Returns °C directly (temperature_unit=celsius).
        """
        try:
            resp = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": self.config.city_lat,
                    "longitude": self.config.city_lon,
                    "daily": "temperature_2m_max",
                    "temperature_unit": "celsius",
                    "timezone": self.config.city_timezone,
                    "start_date": target_date,
                    "end_date": target_date,
                    # Default Open-Meteo model is ECMWF IFS for this region
                },
                timeout=10,
            )
            resp.raise_for_status()
            high = resp.json()["daily"]["temperature_2m_max"][0]
            if high is None:
                self.logger.warning(f"Open-Meteo ECMWF: returned None for {target_date}")
                return None
            return WeatherForecast(
                "Open-Meteo-ECMWF", target_date, high,
                datetime.utcnow().isoformat(), confidence=0.9,
            )
        except Exception as e:
            self.logger.warning(f"Open-Meteo ECMWF fetch failed: {e}")
            return None

    def _fetch_open_meteo_bom(self, target_date: str) -> Optional[WeatherForecast]:
        """
        NWS substitute for Buenos Aires — tries two alternative Open-Meteo
        model endpoints to get a second independent forecast opinion.

        Primary attempt: Météo-France ARPEGE/AROME global model — reliable
          global coverage with good Southern Hemisphere skill.
          Endpoint: api.open-meteo.com/v1/meteofrance

        Fallback attempt: BOM ACCESS-G (Bureau of Meteorology) — strong
          Southern Hemisphere model but occasionally returns None for
          dates beyond its initialised forecast horizon.
          Endpoint: api.open-meteo.com/v1/bom

        Both return Celsius directly. A None value in the response array
        (valid API behaviour for out-of-range dates) is treated as a miss
        and the next candidate is tried.

        NWS (api.weather.gov) is US-only and returns HTTP 404 for any
        non-US coordinates — it is completely absent from this bot.
        """
        params = {
            "latitude": self.config.city_lat,
            "longitude": self.config.city_lon,
            "daily": "temperature_2m_max",
            "temperature_unit": "celsius",
            "timezone": self.config.city_timezone,
            "start_date": target_date,
            "end_date": target_date,
        }
        candidates = [
            ("Open-Meteo-MeteoFrance", "https://api.open-meteo.com/v1/meteofrance", 0.85),
            ("Open-Meteo-BOM",         "https://api.open-meteo.com/v1/bom",         0.82),
        ]
        for source_name, url, confidence in candidates:
            try:
                resp = requests.get(url, params=params, timeout=10)
                resp.raise_for_status()
                high = resp.json()["daily"]["temperature_2m_max"][0]
                if high is None:
                    self.logger.warning(
                        f"{source_name}: returned None for {target_date}, trying next model")
                    continue
                return WeatherForecast(
                    source_name, target_date, high,
                    datetime.utcnow().isoformat(), confidence=confidence,
                )
            except Exception as e:
                self.logger.warning(f"{source_name} fetch failed: {e}")
        return None

    def _fetch_accuweather(self, target_date: str) -> Optional[WeatherForecast]:
        """
        AccuWeather — requires:
          ACCUWEATHER_API_KEY env var
          ACCUWEATHER_LOCATION_KEY_BUENOSAIRES env var

        To find the location key for EZE / Buenos Aires:
          curl "http://dataservice.accuweather.com/locations/v1/cities/search
                ?apikey=YOUR_KEY&q=Buenos+Aires&language=en-us"
        Look for the entry whose AdministrativeArea is Buenos Aires province
        and EnglishName is "Buenos Aires". The "Key" field is your location key.

        NOTE: AccuWeather returns temperatures in the unit set by the account
        locale. If your account returns Celsius you're fine. If it returns
        Fahrenheit, you need to convert here. Check the "Unit" field in the
        API response and add a conversion step if needed.
        """
        try:
            url = (f"http://dataservice.accuweather.com/forecasts/v1/daily/5day/"
                   f"{self.config.accuweather_location_key}")
            resp = requests.get(
                url,
                params={"apikey": self.config.accuweather_api_key,
                        "details": "false", "metric": "true"},
                timeout=10,
            )
            resp.raise_for_status()
            target = datetime.strptime(target_date, "%Y-%m-%d").date()
            for day in resp.json()["DailyForecasts"]:
                fc_date = datetime.fromisoformat(
                    day["Date"].replace("Z", "+00:00")
                ).date()
                if fc_date == target:
                    # metric=true → Maximum.Value is in °C
                    return WeatherForecast(
                        "AccuWeather", target_date,
                        day["Temperature"]["Maximum"]["Value"],
                        datetime.utcnow().isoformat(), confidence=0.85,
                    )
            return None
        except Exception as e:
            self.logger.warning(f"AccuWeather fetch failed: {e}")
            return None

    def _fetch_openweathermap(self, target_date: str) -> Optional[WeatherForecast]:
        """
        OpenWeatherMap One Call — metric units so output is native °C.
        No conversion needed.
        """
        try:
            resp = requests.get(
                "https://api.openweathermap.org/data/3.0/onecall",
                params={
                    "lat": self.config.city_lat,
                    "lon": self.config.city_lon,
                    "appid": self.config.openweathermap_api_key,
                    "units": "metric",          # °C output
                    "exclude": "minutely,hourly,alerts",
                },
                timeout=10,
            )
            resp.raise_for_status()
            target = datetime.strptime(target_date, "%Y-%m-%d").date()
            for day in resp.json().get("daily", []):
                if datetime.utcfromtimestamp(day["dt"]).date() == target:
                    return WeatherForecast(
                        "OpenWeatherMap", target_date, day["temp"]["max"],
                        datetime.utcnow().isoformat(), confidence=0.80,
                    )
            return None
        except Exception as e:
            self.logger.warning(f"OpenWeatherMap fetch failed: {e}")
            return None


# ─────────────────────────────────────────────
# Probability Engine
# ─────────────────────────────────────────────

class ProbabilityEngine:
    """
    Converts point forecasts into bucket probability distributions.
    All values are in °C for Buenos Aires.
    Std devs are calibrated in °C (not converted from °F at runtime).
    """

    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("ProbabilityEngine-BuenosAires")

    def compute_probabilities(self, forecasts, buckets, days_out):
        if not forecasts:
            self.logger.error("No forecasts available — using uniform distribution.")
            return {b.label: 1.0 / len(buckets) for b in buckets}

        weights  = np.array([f.confidence for f in forecasts])
        temps    = np.array([f.high_temp_f for f in forecasts])
        mean_temp = np.average(temps, weights=weights)

        if days_out <= 1:
            std = self.config.forecast_std_1day
        elif days_out <= 2:
            std = self.config.forecast_std_2day
        else:
            std = self.config.forecast_std_3day

        # Inflate uncertainty when models disagree (threshold in °C: ~2.2°C ≈ 4°F)
        spread = np.max(temps) - np.min(temps)
        if spread > 2.2:
            std *= 1.0 + (spread - 2.2) / 5.5
            self.logger.info(f"Model spread={spread:.1f}°C, inflating std to {std:.2f}")

        self.logger.info(f"Forecast consensus: {mean_temp:.1f}°C ± {std:.1f}°C (σ)")

        probs = {}
        for bucket in buckets:
            if "or below" in bucket.label or "or lower" in bucket.label:
                # Left tail: P(T ≤ high + 0.5°C)
                p = norm.cdf(bucket.high_f + 0.5, loc=mean_temp, scale=std)
            elif "or higher" in bucket.label or "or above" in bucket.label:
                # Right tail: P(T > low - 0.5°C)
                p = 1.0 - norm.cdf(bucket.low_f - 0.5, loc=mean_temp, scale=std)
            else:
                # Interior 1°C bucket: P(low - 0.5 < T ≤ high + 0.5)
                p = (norm.cdf(bucket.high_f + 0.5, loc=mean_temp, scale=std) -
                     norm.cdf(bucket.low_f  - 0.5, loc=mean_temp, scale=std))
            probs[bucket.label] = max(p, 0.001)

        total = sum(probs.values())
        return {k: v / total for k, v in probs.items()}


# ─────────────────────────────────────────────
# Polymarket Client — Buenos Aires
# ─────────────────────────────────────────────

class PolymarketClient:
    """Market discovery and order placement for Buenos Aires temperature markets."""

    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("PolymarketClient-BuenosAires")
        self.clob_client = None

    def find_active_weather_markets(self, target_date) -> list[dict]:
        """
        Slug pattern: highest-temperature-in-buenos-aires-on-{month}-{day}-{year}
        Confirmed live example: highest-temperature-in-buenos-aires-on-february-21-2026
        Probes target date ±2 days as fallback.
        target_date must be a datetime object.
        """
        def build_slug(date):
            return (
                self.config.city_slug_prefix
                + date.strftime("%B").lower()
                + "-" + str(date.day)
                + "-" + date.strftime("%Y")
            )

        queried_slugs: set[str]   = set()
        collected_slugs: set[str] = set()
        markets: list[dict]       = []

        for offset in [0, 1, -1, 2, -2]:
            probe_date = target_date + timedelta(days=offset)
            slug = build_slug(probe_date)
            if slug in queried_slugs:
                continue
            queried_slugs.add(slug)

            try:
                url  = f"{self.config.gamma_host}/events?slug={slug}"
                resp = requests.get(url, timeout=10)
                resp.raise_for_status()
                for event in resp.json():
                    event_slug = event.get("slug", "")
                    if event_slug in collected_slugs:
                        continue
                    collected_slugs.add(event_slug)
                    for market in event.get("markets", []):
                        market["event_slug"]  = event_slug
                        market["event_title"] = event.get(
                            "title", event.get("question", "Unknown"))
                        markets.append(market)
            except Exception as e:
                self.logger.warning(f"Slug probe failed for {slug}: {e}")

        self.logger.info(
            f"Found {len(markets)} active Buenos Aires temperature markets")
        return markets

    def get_market_buckets(self, event_slug: str) -> list[TemperatureBucket]:
        try:
            resp = requests.get(
                f"{self.config.gamma_host}/events",
                params={"slug": event_slug}, timeout=15)
            resp.raise_for_status()
            events = resp.json()
            if not events:
                self.logger.warning(f"No event found for slug: {event_slug}")
                return []
            buckets = []
            for market in events[0].get("markets", []):
                label    = market.get("groupItemTitle", market.get("question", ""))
                token_id = market.get("clobTokenIds", ["", ""])[0]
                low_c, high_c = self._parse_bucket_label(label)
                if low_c is None:
                    continue
                raw_price = market.get("outcomePrices", "[0.5,0.5]")
                yes_price = float(
                    raw_price.strip("[]").split(",")[0].strip().strip('"'))
                buckets.append(TemperatureBucket(
                    label=label, low_f=low_c, high_f=high_c,
                    token_id=token_id, yes_price=yes_price,
                    no_price=1.0 - yes_price,
                    volume=float(market.get("volume", 0)),
                ))
            buckets.sort(key=lambda b: b.low_f)
            self.logger.info(f"Loaded {len(buckets)} buckets for {event_slug}")
            return buckets
        except Exception as e:
            self.logger.error(f"Bucket fetch failed: {e}")
            return []

    def place_limit_order(self, signal: TradeSignal) -> Optional[str]:
        if self.config.dry_run:
            self.logger.info(
                f"[DRY RUN] Would place {signal.side} on '{signal.bucket_label}' "
                f"@ {signal.limit_price:.3f} for ${signal.size_dollars:.2f} "
                f"(edge: {signal.edge_cents:.1f}¢)")
            return "DRY_RUN_ORDER"
        try:
            self.logger.info(
                f"[LIVE] Placing {signal.side} on '{signal.bucket_label}' "
                f"@ {signal.limit_price:.3f} for ${signal.size_dollars:.2f}")
            return None
        except Exception as e:
            self.logger.error(f"Order placement failed: {e}")
            return None

    def _parse_bucket_label(self, label: str):
        """
        Parse Buenos Aires bucket labels into (low_celsius, high_celsius).

        Observed label formats from Polymarket API:
          '27°C or below'   → (-999.0, 27.0)
          '28°C'            → (28.0,   28.0)   single-degree bucket
          '29°C'            → (29.0,   29.0)
          '34°C or higher'  → (34.0,  999.0)

        For single-degree buckets the CDF integration uses ±0.5°C half-width,
        which is correct for 1°C-wide buckets (same logic as 2°F buckets in NYC).
        """
        # Strip degree symbols and units
        clean = (label.replace("°C", "").replace("°F", "")
                      .replace("°", "").strip())

        # Tail: "or below" / "or lower"
        if "or below" in clean or "or lower" in clean:
            num = "".join(c for c in clean.split("or")[0]
                          if c.isdigit() or c in "-.")
            try:
                return (-999.0, float(num))
            except ValueError:
                return (None, None)

        # Tail: "or higher" / "or above"
        if "or higher" in clean or "or above" in clean:
            num = "".join(c for c in clean.split("or")[0]
                          if c.isdigit() or c in "-.")
            try:
                return (float(num), 999.0)
            except ValueError:
                return (None, None)

        # Range bucket: "28-29" (2-degree) — keep for forward compat
        parts = clean.split("-")
        if len(parts) == 2:
            try:
                return (float(parts[0].strip()), float(parts[1].strip()))
            except ValueError:
                pass

        # Single-degree bucket: "28" → treat as [28, 28] (±0.5 applied in engine)
        try:
            val = float(clean)
            return (val, val)
        except ValueError:
            pass

        return (None, None)


# ─────────────────────────────────────────────
# Trading Engine
# ─────────────────────────────────────────────

class TradingEngine:
    def __init__(self, config: BotConfig):
        self.config = config
        self.logger = logging.getLogger("TradingEngine-BuenosAires")

    def generate_signals(self, buckets, our_probs):
        signals = []
        for bucket in buckets:
            our_p    = our_probs.get(bucket.label, 0)
            market_p = bucket.yes_price

            yes_edge = (our_p - market_p) * 100
            if (yes_edge >= self.config.min_edge_cents
                    and self.config.min_yes_price
                    <= bucket.yes_price
                    <= self.config.max_yes_price):
                signals.append(TradeSignal(
                    bucket_label=bucket.label, side="BUY_YES",
                    limit_price=bucket.yes_price,
                    size_dollars=min(self.config.max_position_per_bucket,
                                    self._kelly_size(our_p, bucket.yes_price)),
                    edge_cents=yes_edge, our_prob=our_p, market_prob=market_p,
                    token_id=bucket.token_id,
                ))

            no_edge = (market_p - our_p) * 100
            if (no_edge >= self.config.min_edge_cents
                    and bucket.no_price >= self.config.min_no_price):
                signals.append(TradeSignal(
                    bucket_label=bucket.label, side="BUY_NO",
                    limit_price=bucket.no_price,
                    size_dollars=min(self.config.max_position_per_bucket,
                                    self._kelly_size(1 - our_p, bucket.no_price)),
                    edge_cents=no_edge, our_prob=1 - our_p,
                    market_prob=1 - market_p, token_id=bucket.token_id,
                ))

        signals.sort(key=lambda s: s.edge_cents, reverse=True)
        total_exposure = 0.0
        filtered = []
        for sig in signals:
            if total_exposure + sig.size_dollars <= self.config.max_total_exposure:
                filtered.append(sig)
                total_exposure += sig.size_dollars
        self.logger.info(
            f"Generated {len(filtered)} trade signals (${total_exposure:.0f} total)")
        return filtered

    def _kelly_size(self, prob, price):
        if price <= 0 or price >= 1:
            return 0
        b = (1.0 / price) - 1.0
        kelly = (b * prob - (1 - prob)) / b
        return max(kelly / 2.0, 0) * self.config.max_position_per_bucket


# ─────────────────────────────────────────────
# Main Bot
# ─────────────────────────────────────────────

class WeatherTradingBot:
    def __init__(self, config: BotConfig):
        self.config       = config
        self.weather      = WeatherAggregator(config)
        self.probability  = ProbabilityEngine(config)
        self.polymarket   = PolymarketClient(config)
        self.trading      = TradingEngine(config)
        self.paper_logger = PaperTradeLogger(config.db_file)
        self.logger       = logging.getLogger("WeatherBot-BuenosAires")

    def run_cycle(self, target_date: Optional[str] = None):
        self.logger.info("=" * 60)
        self.logger.info(
            f"Starting Buenos Aires cycle at {datetime.now().isoformat()}")

        if not target_date:
            target_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")

        days_out = (
            datetime.strptime(target_date, "%Y-%m-%d").date()
            - datetime.now().date()
        ).days
        self.logger.info(f"Target date: {target_date} ({days_out} day(s) out)")

        forecasts = self.weather.get_all_forecasts(target_date)
        if not forecasts:
            self.logger.error("No forecasts retrieved. Skipping cycle.")
            return

        markets = self.polymarket.find_active_weather_markets(
            datetime.strptime(target_date, "%Y-%m-%d")
        )
        if not markets:
            self.logger.warning("No active Buenos Aires weather markets found.")
            return

        today = datetime.now().date()
        seen_event_slugs: set[str] = set()
        for market in markets:
            slug     = market.get("event_slug", "")
            question = market.get("event_title", "Unknown")

            if slug in seen_event_slugs:
                continue
            seen_event_slugs.add(slug)

            end_date_str = market.get("endDate", "")
            if end_date_str:
                try:
                    event_date = datetime.strptime(
                        end_date_str[:10], "%Y-%m-%d").date()
                    if event_date < today:
                        self.logger.info(
                            f"Skipping past market: {slug} "
                            f"(ended {end_date_str[:10]})")
                        continue
                except ValueError:
                    pass

            self.logger.info(f"\nAnalyzing: {question}")
            buckets = self.polymarket.get_market_buckets(slug)
            if not buckets:
                continue

            our_probs = self.probability.compute_probabilities(
                forecasts, buckets, days_out)
            self._display_analysis(buckets, our_probs)

            signals = self.trading.generate_signals(buckets, our_probs)
            self.paper_logger.log_cycle(
                target_date, question, buckets, our_probs, signals)

            for signal in signals:
                self._display_signal(signal)
                order_id = self.polymarket.place_limit_order(signal)
                if order_id:
                    self.logger.info(f"  → Order: {order_id}")

    def _display_analysis(self, buckets, our_probs):
        self.logger.info("\n" + "-" * 75)
        self.logger.info(
            f"{'Bucket':<16} {'Market':>8} {'Ours':>8} {'Edge':>8} {'Signal':>10}")
        self.logger.info("-" * 75)
        for b in buckets:
            our_p = our_probs.get(b.label, 0)
            edge  = (our_p - b.yes_price) * 100
            sig   = ("BUY YES" if edge > 0 else "BUY NO") \
                    if abs(edge) >= self.config.min_edge_cents else "—"
            self.logger.info(
                f"{b.label:<16} {b.yes_price:>7.1%} {our_p:>7.1%} "
                f"{edge:>+7.1f}¢ {sig:>10}")
        self.logger.info("-" * 75)

    def _display_signal(self, signal):
        self.logger.info(
            f"\n  📊 TRADE: {signal.side} '{signal.bucket_label}' "
            f"@ {signal.limit_price:.3f} for ${signal.size_dollars:.2f}")
        self.logger.info(
            f"     Edge: {signal.edge_cents:.1f}¢ | "
            f"Our P: {signal.our_prob:.1%} | Market P: {signal.market_prob:.1%}")

    def run_loop(self):
        self.logger.info("Starting Buenos Aires trading loop...")
        while True:
            try:
                self.run_cycle()
            except KeyboardInterrupt:
                self.logger.info("Shutting down...")
                break
            except Exception as e:
                self.logger.error(f"Cycle failed: {e}", exc_info=True)
            self.logger.info(f"Sleeping {self.config.poll_interval_seconds}s...")
            time.sleep(self.config.poll_interval_seconds)


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Polymarket Weather Trading Bot — Buenos Aires")
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--live",    action="store_true")
    parser.add_argument("--once",    action="store_true")
    parser.add_argument("--date",    type=str, default=None)
    parser.add_argument("--min-edge",     type=float, default=4.0)
    parser.add_argument("--max-position", type=float, default=50.0)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    config = BotConfig(
        dry_run=not args.live,
        min_edge_cents=args.min_edge,
        max_position_per_bucket=args.max_position,
        accuweather_api_key=os.getenv("ACCUWEATHER_API_KEY", ""),
        accuweather_location_key=os.getenv("ACCUWEATHER_LOCATION_KEY_BUENOSAIRES", ""),
        openweathermap_api_key=os.getenv("OPENWEATHERMAP_API_KEY", ""),
    )

    mode = "🔒 DRY RUN" if config.dry_run else "🔴 LIVE TRADING"
    logging.getLogger().info(f"{mode} MODE — Buenos Aires bot")

    bot = WeatherTradingBot(config)
    if args.once:
        bot.run_cycle(target_date=args.date)
    else:
        bot.run_loop()


if __name__ == "__main__":
    main()
