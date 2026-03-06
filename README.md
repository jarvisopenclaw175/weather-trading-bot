# Polymarket Weather Trading Bot

Automated trading bot for NYC temperature prediction markets on Polymarket. Pulls forecasts from multiple weather APIs, builds probability distributions, detects edge against market prices, and places limit orders via the Polymarket CLOB API.

## How It Works

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Weather     │    │  Probability │    │  Polymarket  │    │   Trading    │
│  Aggregator   │───▶│    Engine    │───▶│   Client     │───▶│   Engine     │
│              │    │              │    │              │    │              │
│ • Open-Meteo │    │ • Weighted   │    │ • Market     │    │ • Edge       │
│ • NWS API    │    │   average    │    │   discovery  │    │   detection  │
│ • AccuWeather│    │ • Normal dist│    │ • Price feed │    │ • Kelly size │
│ • OWM        │    │ • Uncertainty│    │ • Order book │    │ • Limit      │
│              │    │   modeling   │    │ • CLOB orders│    │   orders     │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

### Strategy Loop (every 30 min)

1. **Discover** active NYC temperature markets on Polymarket
2. **Pull** high-temperature forecasts from 2-4 weather APIs
3. **Build** a probability distribution across 2°F buckets using a normal model
4. **Compare** our probabilities to Polymarket's implied probabilities
5. **Generate** trade signals where edge exceeds threshold (default: 4¢)
6. **Size** positions using half-Kelly criterion
7. **Place** limit orders via the CLOB API

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.template .env
# Edit .env with your keys
```

**Minimum required:** No API keys needed for a basic run (Open-Meteo and NWS are free and keyless). For better forecasts, add AccuWeather and/or OpenWeatherMap keys.

**For live trading:** You need a funded Polygon wallet with USDC on Polymarket.

### 3. Run in dry-run mode (recommended first)

```bash
python weather_trading_bot_nyc.py --dry-run --once
```

This will:
- Pull weather data
- Analyze the market
- Show you what trades it *would* make
- Not place any real orders

### 4. Run live

```bash
python weather_trading_bot_nyc.py --live
```

## Configuration

All parameters are in the `BotConfig` class. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_edge_cents` | 4.0 | Minimum edge to trigger a trade |
| `max_position_per_bucket` | $50 | Max risk on any single bucket |
| `max_total_exposure` | $200 | Max risk across all positions |
| `forecast_std_1day` | 2.5°F | 1-day forecast uncertainty |
| `forecast_std_2day` | 3.5°F | 2-day forecast uncertainty |
| `poll_interval_seconds` | 1800 | Seconds between analysis cycles |

## Architecture Decisions

**Why multiple weather sources?** No single forecast is perfect. Averaging across NWS, Open-Meteo (ECMWF-based), AccuWeather, and OpenWeatherMap reduces bias and gives a more robust estimate. The bot weights each source by historical accuracy.

**Why a normal distribution?** Temperature forecast errors are approximately normally distributed for short-range (1-3 day) forecasts. The standard deviation is calibrated to empirical RMSE values from NWS verification studies (~2.5°F for 1-day, ~3.5°F for 2-day).

**Why half-Kelly sizing?** Full Kelly is theoretically optimal but volatile. Half-Kelly sacrifices ~25% of expected growth for ~50% less variance — essential when your edge estimate itself has uncertainty.

**Why limit orders only?** Market orders on thin weather markets cause massive slippage. Limit orders let you set your price and wait for a counterparty. The bot uses GTC (Good-Til-Cancelled) orders by default.

## Extending the Bot

### Add a new weather source

Add a method to `WeatherAggregator`:

```python
def _fetch_my_source(self, target_date: str) -> Optional[WeatherForecast]:
    # Fetch data from your source
    return WeatherForecast(
        source="MySource",
        target_date=target_date,
        high_temp_f=42.0,
        retrieved_at=datetime.utcnow().isoformat(),
        confidence=0.85,
    )
```

### Add other cities

The bot is designed for NYC (LaGuardia) but can be adapted. Change `lga_lat`/`lga_lon` in config and adjust the market search filter.

### Improve the probability model

The normal distribution is a starting point. Potential improvements:
- Use historical forecast error distributions (which can be skewed)
- Account for weather regime (e.g., frontal passage = bimodal distribution)
- Incorporate hourly forecast data for tighter intraday estimates
- Use ensemble model spread as a direct uncertainty measure

## Risk Warnings

- **This is not financial advice.** Trading on prediction markets involves real financial risk.
- **Weather forecasts are imperfect.** Even 1-day forecasts have ~2.5°F RMSE.
- **Polymarket weather markets are thinly traded.** Liquidity can disappear.
- **The edge is small.** Expect ~3-5¢ per trade. Profits compound over many trades, not single ones.
- **Always start with dry-run mode** and paper trade for at least a week before going live.
- **Never risk money you can't afford to lose.**

## License

MIT
