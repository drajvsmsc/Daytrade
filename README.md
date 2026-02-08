# Day Trading Scanner (Andrew Aziz-Inspired, NSE)

A modular day-trading scanner and analysis app that implements **Stocks in Play** filtering, catalyst + relative volume focus, and common intraday setups from *How to Day Trade for a Living* (3rd ed.).

## Features
- **Stocks in Play gatekeeper** (relative volume + catalyst + liquidity filters).
- Separate screeners per strategy: **ABCD**, **Bull Flag**, **Reversal**, **VWAP**, **Moving Average Trend**, **Support/Resistance**, **ORB (5m/15m)**.
- **Risk management enforced**: minimum 2:1 reward:risk, position sizing, no overnight holds.
- **FastAPI web app** with progress bar and noob-friendly dashboard.
- **Pluggable providers**: Groww + YFinance fallback, YFinance-only, and Mock data.

## Andrew’s 11 Rules (Encoded in `rules.py`)
1. Day trading is not a strategy to get rich quickly.
2. Day trading is not easy and must be treated as a business.
3. No overnight holds.
4. Ask if the stock is moving with the market or due to a unique catalyst.
5. Minimum 2:1 reward:risk.
6. Risk management is the trader’s main job.
7. Trade only Stocks in Play (relative volume + catalyst).
8. Take profit and get out quickly.
9. Hollow candles show buying pressure; filled candles show selling pressure.
10. Indicators indicate; they don’t dictate.
11. Profitable trading is unemotional.

The scanner **enforces** the relevant tradeable rules (3, 4, 5, 6, 7).

## Setup
```bash
cd "/Users/rajvsmsc/Documents/New project/apps/day_trading_scanner"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## Run (Web App)
```bash
uvicorn daytrade.app.api:app --reload --host 0.0.0.0 --port 8010
```
Open `http://localhost:8010`.

### Provider Modes
- **Groww + YFinance fallback**: daily from Groww (NSE), intraday from YFinance.
- **YFinance only**: all data from YFinance (symbols auto-suffixed with `.NS`).
- **Mock**: sample NSE-like data to validate the app without APIs.

Set `GROWW_API_KEY` in your shell when using Groww.

## Configuration
Edit `config.yaml`:
- Account size, max risk per trade, min RR.
- Liquidity and volatility filters.
- Session times (defaults to NSE 09:15–15:30 IST).
- Universe list source (default `groww` for full NSE; fallback `./data/universe_nse.csv`).

## Outputs
Reports are written to `./outputs`:
- `report.json`
- `report.md`

## Tests
```bash
pytest -q
```

## Example Run (Mock)
Select **Mock** in the UI and run the scan. You will see at least 5 tickers with setup results.
