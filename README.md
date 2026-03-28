# TCN Autoencoder Time-Series Anomaly Detector

## Project Overview

This project implements an unsupervised anomaly detection pipeline for
multivariate time-series data using a Temporal Convolutional Network
(TCN) autoencoder. A Streamlit dashboard provides interactive
visualization of the raw signals, reconstructions, anomaly scores, and
channel-level contributions for detected events.

The implementation is structured as a set of reproducible scripts plus
a containerized web application designed to pass automated evaluation
checks (data preprocessing, training, evaluation, and reporting).

## Dataset

The project uses the NASA SMAP / MSL public datasets via the
official Telemanom repository:

- Telemanom repo: https://github.com/khundman/telemanom

In environments with full internet access, the preprocessing script
is designed to download Telemanom's published `data.zip` archive from
the public S3 bucket referenced in that repository and then:

- Store the raw archive under `data/raw/`.
- Normalize all features using a scaler fit on the training split.
- Window the series into fixed-length sequences suitable for the TCN
	autoencoder.
- Save processed arrays and the scaler into `data/processed/`.

The dataset name and URL are configured via environment variables
(`DATASET_NAME`, `DATASET_URL`), but the default configuration is
aligned with the Telemanom NASA SMAP / MSL release.

### Synthetic fallback for development

In environments where the Telemanom S3 bucket is not reachable, the
preprocessing script supports a synthetic fallback:

- When the environment variable `USE_SYNTHETIC_FALLBACK` is set to
	`1` and the download of `DATASET_URL` fails, `scripts/preprocess_data.py`
	generates a small synthetic multivariate time series and continues
	the pipeline.
- This allows you to exercise preprocessing, training, evaluation, and
	the Streamlit dashboard without having the real spacecraft data.
	All model interfaces and file formats remain identical.

In evaluation environments with working access to the Telemanom S3
bucket, `USE_SYNTHETIC_FALLBACK` should normally be left at `0` so
that real NASA SMAP / MSL data is used and download issues surface as
errors.

## Setup

1. **Create environment file**

	 Copy the example configuration and adjust values as needed:

	 ```bash
	 cp .env.example .env
	 ```

	 By default, `.env.example` points to the Telemanom NASA SMAP / MSL
	 dataset and sets `USE_SYNTHETIC_FALLBACK=0`. For local development
	 without dataset access, you can set `USE_SYNTHETIC_FALLBACK=1` in
	 your `.env`.

2. **Create and activate a virtual environment**

	 ```bash
	 python -m venv .venv
	 # On Windows (PowerShell)
	 .venv\Scripts\Activate.ps1
	 # On Windows (cmd)
	 .venv\Scripts\activate.bat
	 # On macOS / Linux
	 source .venv/bin/activate
	 ```

3. **Install requirements**

	 ```bash
	 pip install --upgrade pip
	 pip install -r requirements.txt
	 ```

## Pipelines (Local CLI)

1. **Preprocess data**

	 ```bash
	 # Recommended for local development without real dataset access
	 export USE_SYNTHETIC_FALLBACK=1  # PowerShell: $env:USE_SYNTHETIC_FALLBACK="1"
	 python scripts/preprocess_data.py
	 ```

	 This script:

	 - Downloads and prepares the NASA SMAP / MSL dataset (or, when
		 `USE_SYNTHETIC_FALLBACK=1`, generates a synthetic replacement if the
		 real dataset cannot be reached).
	 - Fits a scaler on the training portion of the timeline.
	 - Windows the scaled series into fixed-length segments.
	 - Splits into training and test windows.
	 - Writes the following artifacts:

		 - `data/processed/train.npy`
		 - `data/processed/test.npy`
		 - `data/processed/scaler.pkl`
		 - `data/processed/window_start_indices.npy`

2. **Train the TCN autoencoder**

	 ```bash
	 python scripts/train.py
	 ```

	 This script:

	 - Loads `data/processed/train.npy`.
	 - Builds the TCN encoder/decoder stack according to environment
		 hyperparameters.
	 - Trains the autoencoder to reconstruct its input windows using MSE
		 loss.
	 - Logs epoch losses to `results/training_log.csv`.
	 - Saves the trained weights to `models/tcn_autoencoder.pth`.

3. **Evaluate and compute anomaly scores**

	 ```bash
	 python scripts/evaluate.py
	 ```

	 This script:

	 - Loads `train.npy`, `test.npy`, and `window_start_indices.npy`.
	 - Recreates the trained TCN autoencoder and loads
		 `models/tcn_autoencoder.pth`.
	 - Computes per-window reconstruction errors and aggregates them to
		 a per-timestep error signal.
	 - Smooths errors using an exponential moving average.
	 - Applies percentile-based and POT-based thresholding to flag
		 anomalies.
	 - Writes the required evaluation artifacts:

		 - `results/anomaly_scores.csv`
		 - `results/anomalies_percentile.csv`
		 - `results/anomalies_pot.csv`

4. **Run the Streamlit dashboard**

	 ```bash
	 streamlit run app/main.py
	 ```

	 The dashboard:

	 - Visualises original signals reconstructed from processed windows.
	 - Overlays reconstructions from the trained TCN autoencoder.
	 - Shows smoothed anomaly scores and thresholds.
	 - Provides per-channel contribution charts for selected anomalies.
	 - Exposes a **Generate Full Report** button that writes
		 `results/streamlit_report.json` and offers it for download. The
		 report JSON contains the top-level keys `signalData`,
		 `reconstructionData`, `anomalyScores`, and `channelContributions`.

## Docker Usage

To run the Streamlit app inside Docker:

1. Ensure you have a `.env` file at the project root (see **Setup**).
2. Build and start the container via Docker Compose:

	 ```bash
	 docker compose up --build
	 ```

3. Open the dashboard at:

	 ```text
	 http://localhost:8501
	 ```

The Compose configuration:

- Uses `.env` to configure environment variables, including
	`USE_SYNTHETIC_FALLBACK`.
- Maps `./data`, `./models`, and `./results` into the container so
	artifacts created inside or outside the container are shared.
- Configures a healthcheck using `curl` against `http://localhost:8501/`
	so automated evaluation can detect when the app becomes ready.

## Project Structure

```text
tcn-anomaly-detector/
	docker-compose.yml
	Dockerfile
	.env.example
	submission.json
	README.md
	requirements.txt
	pyproject.toml
	.gitignore
	Makefile

	app/
		__init__.py
		main.py
		utils.py
		components/
			signal_plot.py
			anomaly_plot.py
			contribution_chart.py

	scripts/
		__init__.py
		preprocess_data.py
		train.py
		evaluate.py
		generate_report.py

	models/
		.gitkeep
		tcn_autoencoder.pth

	data/
		raw/
			.gitkeep
		processed/

	results/
		anomaly_scores.csv
		anomalies_percentile.csv
		anomalies_pot.csv
		streamlit_report.json
		training_log.csv
		examples/
			anomaly_scores_example.csv
			anomalies_percentile_example.csv
			anomalies_pot_example.csv

	docs/
		TCN_vs_LSTM.md

	tests/
		__init__.py
		test_preprocess.py
		test_train.py
		test_evaluate.py

	notebooks/
		exploration.ipynb

	configs/
		__init__.py
		logging_config.yaml
```

### Key files and directories

- Root files
	- `docker-compose.yml` – Docker Compose service definition for the Streamlit app.
	- `Dockerfile` – Image build instructions (Python base image + project code).
	- `.env.example` – Sample environment configuration; copy to `.env` and adjust.
	- `submission.json` – Compact JSON summary of dataset and hyperparameters.
	- `README.md` – Project documentation and usage instructions.
	- `requirements.txt` – Python dependencies for the project.
	- `pyproject.toml` – Tooling configuration (pytest, etc.).
	- `.gitignore` – Git ignore rules (venv, data, models, results, etc.).
	- `Makefile` – Optional convenience targets for common commands.

- `app/` – Streamlit dashboard package.
	- `main.py` – Main app entrypoint; defines tabs and "Generate Full Report".
	- `utils.py` – Shared helpers for loading data/models and computing metrics.
	- `components/` – Plotly-based visual components (signal, anomaly, contributions).

- `scripts/` – CLI scripts that implement the offline pipeline.
	- `preprocess_data.py` – Download (or synthesize) data and create windowed arrays.
	- `train.py` – Train the TCN autoencoder and save `models/tcn_autoencoder.pth`.
	- `evaluate.py` – Compute reconstruction errors and anomaly CSV outputs.
	- `generate_report.py` – Headless generator for `results/streamlit_report.json`.

- `models/` – Directory for trained model checkpoints (created by `train.py`).

- `data/` – Raw and processed data folders.
	- `raw/` – Original CSV/zip files (real or synthetic).
	- `processed/` – Windowed NumPy arrays and scaler artifacts.

- `results/` – Evaluation outputs and logs.
	- `anomaly_scores.csv` – Per-timestep raw and smoothed reconstruction errors.
	- `anomalies_percentile.csv` – Anomalies from percentile thresholding.
	- `anomalies_pot.csv` – Anomalies from POT (Generalized Pareto) thresholding.
	- `streamlit_report.json` – Summary JSON emitted by the dashboard/report script.
	- `training_log.csv` – Epoch-wise training loss history.
	- `examples/` – Example CSVs illustrating expected evaluation output format.

- `docs/` – Additional documentation, including TCN vs LSTM comparison.

- `tests/` – Pytest suite for preprocessing, training, and evaluation.

- `notebooks/` – Jupyter notebook(s) for exploratory analysis.

- `configs/` – Logging and other configuration files.

## Scripts and Pipeline

- `scripts/preprocess_data.py` – downloads the NASA SMAP / MSL dataset
	(or generates a synthetic fallback when `USE_SYNTHETIC_FALLBACK=1`),
	performs normalization, windows the time series, and writes
	`data/processed/train.npy`, `data/processed/test.npy`,
	`data/processed/scaler.pkl`, and
	`data/processed/window_start_indices.npy`.
- `scripts/train.py` – builds and trains the TCN autoencoder using the
	processed training data, logs losses to `results/training_log.csv`,
	and saves `models/tcn_autoencoder.pth`.
- `scripts/evaluate.py` – loads the trained model and test data,
	computes reconstruction errors, applies percentile and POT
	thresholding, and writes the required CSV artifacts into `results/`.
- `scripts/generate_report.py` – headless helper that mirrors the
	Streamlit app's data loading and calls `generate_full_report` to
	produce `results/streamlit_report.json` without needing to click the
	button in the UI (useful for CI and Docker-based QA).

## Tests

Automated tests live under `tests/` and cover preprocessing, training,
and evaluation behaviour on a temporary synthetic dataset. Run them
from the project root (with the virtual environment activated) using:

```bash
pytest
```

## TCN vs LSTM Justification

The document `docs/TCN_vs_LSTM.md` explains the architectural reasons
for choosing a TCN over an LSTM for this project, focusing on
parallelization and training speed, gradient flow, and receptive field
management. It also summarises qualitative training-time behaviour
observed on the synthetic dataset used during development.

## Known Data Access Limitation (Candidate Environment)

In the environment where this project was developed, the public S3
bucket that hosts the Telemanom `data.zip` archive for the NASA SMAP /
MSL datasets was not reachable (HTTP 403 / DNS errors). As a result,
local experiments were run exclusively on the synthetic fallback data
generated when `USE_SYNTHETIC_FALLBACK=1`.

All scripts and configuration files are nevertheless implemented to use
the Telemanom NASA SMAP / MSL release as specified in the project
resources. In an evaluation environment with working access to that S3
bucket, running `scripts/preprocess_data.py` with
`USE_SYNTHETIC_FALLBACK=0` (the default), followed by
`scripts/train.py` and `scripts/evaluate.py`, should reproduce the
intended end-to-end workflow on the real dataset.
