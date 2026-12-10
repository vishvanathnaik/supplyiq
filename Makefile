.PHONY: install data data-fast api app test docker
install:
	pip install -r requirements-dev.txt
data:            ## full pipeline (~4 min, includes SARIMA + Random Forest)
	PYTHONPATH=. python -m supplyiq.services.pipeline
data-fast:       ## quick pipeline (~1 min)
	PYTHONPATH=. python -m supplyiq.services.pipeline --fast
api:
	PYTHONPATH=. uvicorn api.main:app --reload --port 8000
app:
	PYTHONPATH=. streamlit run app/streamlit_app.py
test:
	PYTHONPATH=. python -m pytest -q
docker:
	docker compose up --build
