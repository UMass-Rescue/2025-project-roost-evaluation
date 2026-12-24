.PHONY: check-python create-env activate-env lint unit-test smoke-test run-evaluation fetch-video-dataset video-smoke-test run-video-evaluation update-pins

# The interpreter that creates .venv: the first of python3.13, python3.12 and python3 on the PATH. Python 3.14 is
# not supported; see "Pinned dependencies" in hma/README.md.
PYTHON ?= $(shell command -v python3.13 || command -v python3.12 || echo python3)
VENV_DIR ?= .venv
PY ?= $(VENV_DIR)/bin/python
PIP ?= $(VENV_DIR)/bin/pip
OUTPUT_DIR ?= ./results
HMA_HOST ?= localhost
HMA_PORT ?= 5005

# Stops unless PYTHON, and the Python of an existing .venv, are 3.12 or 3.13.
check-python:
	@for p in "$(PYTHON)" $(wildcard $(PY)); do \
		$$p -c 'import sys; v = sys.version_info[:2]; (3, 12) <= v <= (3, 13) or sys.exit("%s is Python %d.%d; the make targets need Python 3.12 or 3.13." % (sys.argv[1], *v))' "$$p" || { \
			echo "Set PYTHON to a Python 3.12 or 3.13 interpreter, and remove or rename an existing $(VENV_DIR) created with another version. See \"Pinned dependencies\" in hma/README.md." >&2; \
			exit 1; }; \
	done

# An existing .venv is kept, so that another interpreter never writes over it.
create-env: check-python
	[ -e $(PY) ] || $(PYTHON) -m venv $(VENV_DIR)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt -c constraints.txt
	$(PIP) install --no-deps -r requirements-scenedetect.txt -c constraints.txt

activate-env: create-env
	@echo "Environment ready in $(VENV_DIR)."
	@echo "To activate in your shell: source $(VENV_DIR)/bin/activate"
	@echo "Or run commands via: $(PY) script.py"

lint: check-python
	[ -e $(PY) ] || $(PYTHON) -m venv $(VENV_DIR)
	$(PIP) install -q -r hma/requirements-dev.txt
	$(VENV_DIR)/bin/ruff check .

# The HMA and Sentinel suites share module names, so they run as separate pytest sessions.
unit-test: activate-env
	$(PIP) install -q -r hma/requirements-dev.txt -r sentinel/requirements-dev.txt
	status=0; \
	PYTHONPATH=. $(PY) -m pytest hma/unit_tests -v || status=$$?; \
	PYTHONPATH=. $(PY) -m pytest sentinel/tests -v || status=$$?; \
	exit $$status

smoke-test: activate-env
	@echo "Running smoke test locally against HMA at $(HMA_HOST):$(HMA_PORT)..."
	PYTHONPATH=. OUTPUT_DIR=$(OUTPUT_DIR) HMA_HOST=$(HMA_HOST) HMA_PORT=$(HMA_PORT) POSTGRES_HOST=localhost POSTGRES_PORT=55432 BANK_NAME=SMOKE_TEST $(PY) hma/image/evaluate.py

run-evaluation: activate-env
	@echo "Running full evaluation locally against HMA at $(HMA_HOST):$(HMA_PORT)..."
	PYTHONPATH=. OUTPUT_DIR=$(OUTPUT_DIR) HMA_HOST=$(HMA_HOST) HMA_PORT=$(HMA_PORT) POSTGRES_HOST=localhost POSTGRES_PORT=55432 EVAL_MODE=test $(PY) hma/image/evaluate.py

fetch-video-dataset:
	bash hma/video/resources/fetch_dataset.sh

video-smoke-test: activate-env
	@echo "Running video smoke test locally against HMA at $(HMA_HOST):$(HMA_PORT)..."
	PYTHONPATH=. OUTPUT_DIR=$(OUTPUT_DIR) HMA_HOST=$(HMA_HOST) HMA_PORT=$(HMA_PORT) POSTGRES_HOST=localhost POSTGRES_PORT=55432 $(PY) hma/video/smoke_test.py

run-video-evaluation: activate-env
	@echo "Running video evaluation locally against HMA at $(HMA_HOST):$(HMA_PORT)..."
	PYTHONPATH=. OUTPUT_DIR=$(OUTPUT_DIR) HMA_HOST=$(HMA_HOST) HMA_PORT=$(HMA_PORT) POSTGRES_HOST=localhost POSTGRES_PORT=55432 $(PY) hma/video/evaluate.py

# Rebuild both images without their constraints and write the versions they install; see "Pinned dependencies" in hma/README.md.
# The local version label (+cpu) is dropped, so every PYTORCH_CUDA variant installs the same release.
define write-pins
	docker build --no-cache --build-arg PIP_CONSTRAINT= -f $(1) -t roost-unpinned .
	{ sed -n '/^#/p' $(2); docker run --rm roost-unpinned pip freeze | grep '==' | sed 's/+[a-z0-9.]*$$//'; } > $(2).new
	grep -q '^[^#].*==' $(2).new && mv $(2).new $(2)
	docker image rm roost-unpinned
endef

update-pins:
	$(call write-pins,Dockerfile,constraints.txt)
	$(call write-pins,hma/Dockerfile.hma,hma/constraints-hma.txt)
