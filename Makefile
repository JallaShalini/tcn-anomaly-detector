PYTHON := python

.PHONY: env install preprocess train evaluate app docker-up

env:
	$(PYTHON) -m venv .venv

install:
	. .venv/Scripts/activate && pip install --upgrade pip && pip install -r requirements.txt

preprocess:
	. .venv/Scripts/activate && $(PYTHON) scripts/preprocess_data.py

train:
	. .venv/Scripts/activate && $(PYTHON) scripts/train.py

evaluate:
	. .venv/Scripts/activate && $(PYTHON) scripts/evaluate.py

app:
	. .venv/Scripts/activate && streamlit run app/main.py

docker-up:
	docker compose up --build
