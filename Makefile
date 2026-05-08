PYTHON  := python
SHELL   := bash
.DEFAULT_GOAL := help

# ── Training defaults (override on the command line) ──────────────────────────
DAYS ?= 90

# ──────────────────────────────────────────────────────────────────────────────

.PHONY: install
install:          ## Install all Python dependencies
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

.PHONY: run
run:              ## Launch the Streamlit dashboard (http://localhost:8501)
	streamlit run dashboard/app.py --server.port 8501

.PHONY: run-dev
run-dev:          ## Launch with hot-reload on file save
	streamlit run dashboard/app.py --server.port 8501 --server.runOnSave true

.PHONY: fetch
fetch:            ## Smoke-test OpenAQ v3 API for all configured cities (needs OPENAQ_API_KEY)
	$(PYTHON) -c "\
from src.data.fetcher import OpenAQFetcher, CITIES; \
f = OpenAQFetcher(); \
print('API key:', 'found' if f.has_api_key() else 'MISSING — set OPENAQ_API_KEY'); \
[print(city, '->', ('OK  rows=' + str(len(f.fetch(city, days=7)))) if f.fetch(city, days=7) is not None else 'No data') \
 for city in CITIES] if f.has_api_key() else None"

.PHONY: lint
lint:             ## Check code style with flake8
	$(PYTHON) -m flake8 src/ dashboard/ --max-line-length=100 --extend-ignore=E203,W503

.PHONY: format
format:           ## Auto-format all source files with black
	$(PYTHON) -m black src/ dashboard/ --line-length=100

.PHONY: test
test:             ## Run the test suite
	$(PYTHON) -m pytest tests/ -v --tb=short

# ── Model training ────────────────────────────────────────────────────────────

.PHONY: list-cities
list-cities:      ## List the cities included in the combined training dataset
	$(PYTHON) scripts/train.py --list-cities

.PHONY: train
train:            ## Train one SARIMA on all 5 cities combined  [DAYS=90]
	$(PYTHON) scripts/train.py --days $(DAYS)

# ──────────────────────────────────────────────────────────────────────────────

.PHONY: clean
clean:            ## Remove Python cache and generated artefacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -f data/processed/*.csv models/*.h5 models/*.pkl models/*.keras 2>/dev/null || true

.PHONY: help
help:
	@echo ""
	@echo "  AQI Forecast Dashboard"
	@echo "  ────────────────────────────────────────────"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo ""
