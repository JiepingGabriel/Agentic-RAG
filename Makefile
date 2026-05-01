.PHONY: install install-dev fmt lint test ingest ask eval clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev,ui]"

fmt:
	ruff format src tests scripts

lint:
	ruff check src tests scripts

test:
	pytest

ingest:
	python scripts/ingest.py

ask:
	python scripts/ask.py "$(Q)"

eval:
	python -m agentic_rag.eval --eval-set data/eval/eval_set.jsonl

ablation:
	python scripts/ablation.py

ablation-judge:
	python scripts/ablation.py --judge

compare:
	python scripts/compare.py

compare-no-judge:
	python scripts/compare.py --no-judge

ui:
	streamlit run app/streamlit_app.py

clean:
	rm -rf data/index .chroma chroma .pytest_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
