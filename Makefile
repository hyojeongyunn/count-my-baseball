# All heavy work runs inside the container.
export HOST_UID := $(shell id -u)
export HOST_GID := $(shell id -g)

.PHONY: build shell check test figures paper

build:            ## build the image (PyTorch 2.7.1 + CUDA 12.6, TeX Live)
	@test -f .env || cp .env.example .env
	docker compose build

shell:            ## interactive shell with GPUs, repo mounted at /workspace
	docker compose run --rm dev /bin/bash

test:             ## unit tests (CPU, no API calls)
	docker compose run --rm dev python -m pytest -q

figures:          ## regenerate every figure, table and number of the paper from outputs/
	docker compose run --rm dev bash scripts/figures/make_all.sh

paper:            ## build paper/main.pdf
	docker compose run --rm dev bash -c "cd paper && latexmk -pdf -interaction=nonstopmode main.tex"
