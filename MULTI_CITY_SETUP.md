# Multi-City Weather Trading Bot Setup

Three independent Polymarket weather trading bots running on the same Pi,
one per city. Each is a self-contained Python script with its own SQLite
database, log file, and systemd service.

---

## City Summary

| City          | Bot file                              | DB file                        | Service file                    | Unit |
|---------------|---------------------------------------|--------------------------------|---------------------------------|------|
| NYC           | weather_trading_bot_nyc.py                | paper_trading.db               | weatherbot.service              | °F   |
| Miami         | weather_trading_bot_miami.py          | paper_trading_miami.db         | weather-bot-miami.service       | °F   |
| Buenos Aires  | weather_trading_bot_buenosaires.py    | paper_trading_buenosaires.db   | weather-bot-buenosaires.service | °C   |

---

## Weather Sources Per City

### NYC (°F)
| Source       | API                       | Key required | Notes                              |
|--------------|---------------------------|--------------|------------------------------------|
| Open-Meteo   | api.open-meteo.com        | No           | ECMWF ensemble, primary            |
| NWS          | api.weather.gov           | No           | LaGuardia grid point, authoritative|
| AccuWeather  | dataservice.accuweather.com | Yes        | Location key hardcoded: 2627477    |
| OpenWeatherMap | api.openweathermap.org  | Yes          | Imperial units (°F)                |

### Miami (°F)
| Source       | API                       | Key required | Notes                                      |
|--------------|---------------------------|--------------|--------------------------------------------|
| Open-Meteo   | api.open-meteo.com        | No           | ECMWF ensemble, primary                    |
| NWS-MFL      | api.weather.gov           | No           | Miami (MFL) office, US coverage applies    |
| AccuWeather  | dataservice.accuweather.com | Yes        | Key from ACCUWEATHER_LOCATION_KEY_MIAMI    |
| OpenWeatherMap | api.openweathermap.org  | Yes          | Imperial units (°F)                        |

### Buenos Aires (°C)
| Source           | API                    | Key required | Notes                                            |
|------------------|------------------------|--------------|--------------------------------------------------|
| Open-Meteo ECMWF | api.open-meteo.com     | No           | Primary, global model                            |
| Open-Meteo BOM   | api.open-meteo.com/bom | No           | **NWS substitute** — Bureau of Meteorology model, excellent Southern Hemisphere skill |
| AccuWeather      | dataservice.accuweather.com | Yes     | Key from ACCUWEATHER_LOCATION_KEY_BUENOSAIRES, metric=true in request |
| OpenWeatherMap   | api.openweathermap.org | Yes          | metric units (°C), no conversion needed          |

**NWS limitation:** NWS (api.weather.gov) only covers US territories and returns
HTTP 404 for any non-US coordinates. Buenos Aires uses two Open-Meteo calls
with different underlying models (ECMWF and BOM) to achieve the same
ensemble-diversity purpose.

---

## Environment Variables

All bots read from  (or system environment).

### Shared keys (all three bots use the same Polymarket credentials)


### City-specific location keys


To find an AccuWeather location key:


---

## Polymarket Market Slugs

Each bot uses a deterministic slug pattern to find markets on the Gamma API:

| City          | Slug pattern                                              | Example                                              |
|---------------|-----------------------------------------------------------|------------------------------------------------------|
| NYC           |      | highest-temperature-in-nyc-on-february-21-2026       |
| Miami         |    | highest-temperature-in-miami-on-february-21-2026     |
| Buenos Aires  |  | highest-temperature-in-buenos-aires-on-february-21-2026 |

Month is full lowercase name, day has no leading zero.
Each bot probes ±2 days around the target date as a fallback.

---

## Deploying systemd Services

The service files are pre-written in the project directory. Install them with:



Check service status:


---

## Log Files

| Bot          | Log location                                                          |
|--------------|-----------------------------------------------------------------------|
| NYC          | journalctl -u weatherbot (systemd journal, no file log configured)    |
| Miami        | /home/pi/trading-bot/weather-trading-bot/miami_bot.log               |
| Buenos Aires | /home/pi/trading-bot/weather-trading-bot/buenosaires_bot.log         |

Tail logs:


---

## Running Manually



---

## Viewing Paper Trade Results

Each city has its own SQLite DB. Use  pointing at the
right DB:



---

## Buenos Aires — Celsius Notes

Buenos Aires Polymarket markets resolve in °C with 1°C-wide buckets.
The bot models everything in °C natively:
- Open-Meteo returns 
- OpenWeatherMap uses 
- AccuWeather uses  query param
- Forecast std devs are calibrated in °C (1.4/1.9/2.8 for 1/2/3+ day horizons)
- Bucket parser handles  labels and single-degree buckets (e.g. )

Do not convert °C→°F internally. The Polymarket resolution source
(Wunderground, SAEZ station) uses °C, and all probability modelling
must be in the same unit as the market buckets.

---

## Concurrent Operation

All three bots run independently on the same Pi with no shared state.
Isolation is guaranteed by:
- Separate Python processes (separate systemd services)
- Separate SQLite databases (paper_trading.db / _miami.db / _buenosaires.db)
- Separate log files
- Separate Polymarket market slugs (different city names in URL)
- Shared Polymarket API credentials are read-only for market discovery

The bots do not communicate with each other. Each runs its own 30-minute
polling loop offset by whenever it was started.
