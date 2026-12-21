ifeq ($(OS),Windows_NT)
	PYTHON := .venv/Scripts/python.exe
else
	PYTHON := .venv/bin/python
endif
PYTEST := $(PYTHON) -m pytest
RUFF := $(PYTHON) -m ruff
MYPY := $(PYTHON) -m mypy
UVICORN := $(PYTHON) -m uvicorn

.PHONY: dev test lint seed e2e

dev:
	$(UVICORN) app.main:app --reload --host 0.0.0.0 --port 8000

test:
	$(PYTEST) --cov=app --cov-report=term-missing

lint:
	$(RUFF) check app tests scripts
	$(MYPY) app

seed:
	$(PYTHON) -m scripts.seed --offline --reset

e2e:
	$(PYTHON) -m scripts.verify_e2e
