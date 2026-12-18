# xuexue-bot

Open-source autonomous AI forecasting bot for [Metaculus FutureEval](https://www.metaculus.com/futureeval/) tournaments (`Seasonal Bot Tournament` and bi-weekly `MiniBench`), released under the MIT License.

## Architecture

1. **Multi-Source Live Research (`src/xuexue_bot/research.py`)**
   - **Prediction Market Consensus**: Queries public APIs on Polymarket, Manifold Markets, and Kalshi to surface real-money crowd odds as a calibration anchor.
   - **Resolution-Source Extraction**: Extracts and fetches non-Metaculus URLs directly referenced in each question's resolution criteria and fine print.
   - **Live News Feed**: Pulls fresh headlines from Google News RSS without requiring paid search keys.
   - **Optional Enrichment**: Automatically incorporates AskNews or online-search LLMs (`:online` via OpenRouter donated credits) when configured in `.env`.
2. **Heterogeneous Ensemble Forecasting (`src/xuexue_bot/bot.py`)**
   - Extends Metaculus's official `forecasting-tools` `ForecastBot` to guarantee compliant binary, multiple-choice, numeric/discrete CDF, date, and conditional submissions.
   - Rotates predictions across a configurable model roster (`FORECAST_MODELS`) to reduce single-model correlation errors, then aggregates predictions cleanly.
   - Enforces outside-view base-rate reasoning, market-anchor checks, and humble 10th–90th intervals.
3. **Unattended Scheduling (`deploy/`)**
   - Ships with `systemd` unit + 30-minute timer files so newly opened 3-hour FutureEval/MiniBench question windows are captured reliably.

## Quickstart

```bash
uv sync --dev
cp .env.example .env
# Fill METACULUS_TOKEN and at least one LLM provider key in .env

# Run offline unit tests
uv run pytest

# Dry-run on official bot-testing-area (publishes nothing)
uv run python main.py --mode test_questions --max-questions 1 --dry-run

# Live run on active FutureEval tournament + MiniBench
uv run python main.py --mode tournament
```

## License

MIT — see [LICENSE](LICENSE).
