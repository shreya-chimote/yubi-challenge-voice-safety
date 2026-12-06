.PHONY: install test run serve docker-build docker-run

install:
	pip install -r requirements.txt

test:
	python -m pytest -v

run:
	python -m pytest -v && python -m src.cli run-benchmark --calls 100000

serve:
	python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8080

docker-build:
	docker build -t sentinel-voice:1.0.0 .

docker-run:
	docker run --rm sentinel-voice:1.0.0
