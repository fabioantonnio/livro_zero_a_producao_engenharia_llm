.PHONY: help install test lint format typecheck train evaluate clean docker-build docker-run

UV := $(shell which uv)
ifeq ($(UV),)
$(warning "uv não encontrado no PATH. Instale: curl -LsSf https://astral.sh/uv/install.sh | sh")
UV := uv
endif
PYTHON := python
DOCKER := docker

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:
	$(UV) sync --all-extras

install-dev:
	$(UV) sync --dev

install-gpu:
	$(UV) sync --extra gpu

pre-commit:
	$(UV) run pre-commit install

lint:
	$(UV) run ruff check .

lint-fix:
	$(UV) run ruff check . --fix

format:
	$(UV) run ruff format .

format-check:
	$(UV) run ruff format --check .

typecheck:
	$(UV) run mypy src/

check: lint format-check typecheck

test:
	$(UV) run pytest tests/unit -v --tb=short

test-integration:
	$(UV) run pytest tests/integration -v --tb=short

test-all:
	$(UV) run pytest -v --tb=short

test-cov:
	$(UV) run pytest tests/unit --cov=src/meu_projeto --cov-report=term-missing --cov-report=html

train:
	$(UV) run python -m scripts.train

train-cpu:
	$(UV) run python -m scripts.train hardware.accelerator=cpu

train-debug:
	$(UV) run python -m scripts.train trainer.max_epochs=1 trainer.limit_train_batches=10 trainer.limit_val_batches=5 logging.wandb.enabled=false

eval:
	$(UV) run python scripts/evaluate.py --checkpoint models/checkpoints/best.pt

eval-test:
	$(UV) run python scripts/evaluate.py --checkpoint models/checkpoints/best.pt --split test

docker-build:
	$(DOCKER) build --target runtime -t meu-projeto:latest .

docker-build-dev:
	$(DOCKER) build --target builder -t meu-projeto:dev .

docker-run:
	$(DOCKER) run --rm -it --gpus all \
		-v $(PWD)/src:/app/src \
		-v $(PWD)/scripts:/app/scripts \
		-v $(PWD)/configs:/app/configs \
		-v $(PWD)/data:/app/data \
		-v $(PWD)/models:/app/models \
		-v $(PWD)/logs:/app/logs \
		-v $(HOME)/.cache/huggingface:/home/appuser/.cache/huggingface \
		meu-projeto:latest bash

docker-jupyter:
	$(DOCKER) run --rm -it --gpus all -p 8888:8888 \
		-v $(PWD)/notebooks:/app/notebooks \
		-v $(PWD)/src:/app/src \
		meu-projeto:dev jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root

docker-compose-up:
	docker-compose up -d

docker-compose-down:
	docker-compose down

dvc-push:
	dvc push

dvc-pull:
	dvc pull

dvc-repro:
	dvc repro

dvc-status:
	dvc status

clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache
	rm -rf logs/profiler logs/tensorboard logs/wandb
	rm -rf models/checkpoints/*.pt
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

clean-all: clean
	rm -rf .venv
	$(DOCKER) system prune -f

update-deps:
	$(UV) lock --upgrade
	$(UV) sync --all-extras

docs-serve:
	$(UV) run mkdocs serve

docs-build:
	$(UV) run mkdocs build