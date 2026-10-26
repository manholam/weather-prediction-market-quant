.PHONY: demo test fetch sample bench site skill

# Local gate: lint, strict typing, tests with coverage.
test:
	uv run ruff check .
	uv run mypy --strict src
	uv run pytest --cov

# Offline end-to-end run (about 1 min): skill study, backtest studies, figures, page grids, report,
# and a tolerance check of curated metrics against reports/golden_metrics.json.
demo:
	uv run python -m weather_pm_quant.reporting.demo

# Timing of the bootstrap and power-curve steps against their time budgets.
bench:
	uv run python -m weather_pm_quant.reporting.bench

# Static Pages artifact (page + JSON grids) in build/site.
site:
	uv run python -m weather_pm_quant.reporting.site build

# Live Polymarket snapshot (public Gamma/CLOB APIs) into the gitignored data/raw/ (optional).
fetch:
	uv run python -m weather_pm_quant.ingest.fetch

# Rebuild the committed real-data sample and data/sample/MANIFEST.json from NOAA and Open-Meteo.
sample:
	uv run python -m weather_pm_quant.ingest.sample

# Rolling out-of-sample forecast skill of the three models -> reports/forecast_skill.json.
skill:
	uv run python -m weather_pm_quant.forecast.skill
