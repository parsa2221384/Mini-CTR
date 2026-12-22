# Mini-CTR

- Name: Parsa Pournemat
- Student ID: 402111067 (also in `params.yaml`)
# Mini-CTR

Mini-CTR is a containerized Click-Through Rate (CTR) prediction pipeline built around the Avazu advertising dataset. It processes advertising impression logs, generates historical CTR-based features, trains a baseline prediction model, evaluates its performance, and registers the resulting model using MLflow.

## Overview

The project predicts the probability that an advertising impression will result in a click.

The prediction can be used by an advertising system to rank and price advertisements. Therefore, producing meaningful and calibrated probabilities is important, rather than simply maximizing classification accuracy.

## Tech Stack

- **Python** – Data processing and model development
- **Docker & Docker Compose** – Containerized execution
- **DVC** – Data and pipeline versioning
- **MLflow** – Experiment tracking and model registry
- **Parquet** – Intermediate data storage
- **GNU Make** – Pipeline command interface

## Requirements

The host machine requires:

- Docker
- Docker Compose v2
- GNU Make
- Git

No additional Python installation is required on the host.

Allocate at least 6 GB of memory to Docker.

## Getting Started

### 1. Download the dataset

```bash
make download
```

This downloads the configured Avazu dataset slice and prepares daily compressed CSV files.

The download configuration is defined in `params.yaml`.

### 2. Run the pipeline

```bash
make train
```

This command executes the complete pipeline:

1. Data ingestion and validation.
2. Feature and historical statistics generation.
3. Model training and evaluation.
4. MLflow model registration.

### 3. Run tests

```bash
make test
```

The test suite uses synthetic data and does not require downloading the real dataset.

## Available Commands

| Command | Description |
|---|---|
| `make download` | Downloads the configured dataset slice. |
| `make data` | Ingests and validates raw data. |
| `make train` | Executes the training pipeline and registers the model. |
| `make test` | Runs the test suite. |
| `make synth` | Generates a synthetic dataset. |
| `make mlflow` | Starts the MLflow tracking server. |
| `make down` | Stops the MLflow service. |
| `make shell` | Opens a shell inside the pipeline container. |
| `make lock` | Regenerates pinned dependencies. |
| `make push` | Pushes DVC-tracked data to the configured remote. |

## Pipeline Architecture

The pipeline consists of the following stages:

1. **Ingestion:** Reads daily impression logs, validates the schema, and generates time-related columns.
2. **Statistics:** Computes historical impression and click counts for different aggregation levels.
3. **Feature Engineering:** Constructs CTR-related features using historical statistics and smoothing.
4. **Training:** Trains a baseline CTR prediction model.
5. **Evaluation:** Measures prediction quality using Normalized Cross-Entropy (NCE).
6. **Model Registration:** Registers the trained model in MLflow.

DVC manages the pipeline dependencies and execution through `dvc.yaml`, while `params.yaml` contains configurable parameters.

## Model and Evaluation

### Baseline Model

The project implements a backoff CTR baseline using historical click-through rates.

Predictions are generated using the following hierarchy:

1. Publisher-level CTR (`site_id`), when sufficient historical observations are available.
2. Device-model-level CTR, when publisher-level statistics are insufficient.
3. Global CTR as the fallback.

The minimum observation threshold and smoothing parameters are configurable through `params.yaml`.

### Evaluation Metric: NCE

The primary evaluation metric is Normalized Cross-Entropy (NCE).

NCE compares the model's log loss against a reference predictor that always predicts the average CTR of the evaluation dataset.

- NCE = 1: Equivalent to the reference predictor.
- NCE < 1: Better than the reference predictor.
- NCE > 1: Worse than the reference predictor.

Unlike AUC, NCE evaluates the quality of predicted probabilities, making it particularly relevant for CTR applications where probability calibration matters.

## Data Leakage Prevention

The pipeline follows a chronological evaluation strategy.

For each day, historical statistics are computed exclusively from observations belonging to earlier days.

For example, statistics used to score day 4 are generated using data from days 1–3.

Hyperparameter tuning is performed on day 3, while day 4 is reserved for evaluation.

This separation prevents future information from leaking into training features or evaluation predictions.

## Experiment Tracking and Model Registry

MLflow is used to track experiments and manage registered models.

The tracking interface is available at:

`http://localhost:5000`

Registered models are stored with their associated feature parameters, training information, and evaluation metrics.

## Configuration

Project configuration is managed through:

- `params.yaml` – Dataset selection, model parameters, and pipeline configuration.
- `dvc.yaml` – Pipeline stages and dependencies.
- `docker-compose.yml` – Container orchestration.
- `requirements.in` and `requirements.txt` – Python dependencies.

## Testing

The test suite validates data ingestion, schema constraints, historical statistics, feature generation, and model-related functionality.

Synthetic data can be used to test the pipeline without downloading the full dataset.
