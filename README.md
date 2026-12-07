# GlowUp AI

Skin analysis and skincare product recommendation app.

From a face photo, the application:
1. **detects acne** (vision model, `acne` service)
2. **detects skin type** oily / dry / normal (vision model, `oily` service)
3. **recommends products** tailored to the diagnosis via semantic search (Chroma RAG + Groq, `product` service)

Everything is exposed through a **Streamlit** interface ("GlowUp AI"), live at
https://ineslgr-glowup-app.hf.space.

## Documentation

| Document | Content |
|---|---|
| [`docs/cahier_des_charges.md`](docs/cahier_des_charges.md) | Requirements (functional, technical, economic, GDPR, accessibility) and compliance |
| [`docs/architecture.md`](docs/architecture.md) | Services and data flow |
| [`docs/api.md`](docs/api.md) | API guide: inputs, outputs, examples |
| [`docs/adr/`](docs/adr/) | Decision records: hosting, logging, monitoring, retraining and rollback |
| [`docs/rgpd.md`](docs/rgpd.md), [`docs/budget.md`](docs/budget.md) | GDPR and cost details |

---

## Installation (local development)

### 1. Install uv

**Mac / Linux**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell)**
```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Restart the terminal after installation.

### 2. Install dependencies

```bash
uv sync
```

---

## Data

The raw datasets are included in the repo (`data/raw/`) to make the project reproducible. They are public datasets available on Kaggle:
- [Oily, Dry and Normal Skin Types](https://www.kaggle.com/datasets/shakyadissanayake/oily-dry-and-normal-skin-types-dataset)
- [Acne Dataset](https://www.kaggle.com/datasets/nayanchaure/acne-dataset)
- [Skincare Products and their Ingredients](https://www.kaggle.com/datasets/eward96/skincare-products-and-their-ingredients)
- [Amazon Skincare Products](https://www.kaggle.com/datasets/namantrisoliya/amazon-skincare-products)
- [Dermstore Skincare Products](https://www.kaggle.com/datasets/crawlfeeds/dermstore-skincare-products-and-ingredients-dataset)

### Generated data

In addition to the public datasets, the skin-type training set was augmented with
**AI-generated face images produced with Google Gemini**, stored in
`data/raw/skin_images/generated_dataset/`. They are organized by class:

| Class    | Images |
|----------|--------|
| `dry`    | 303    |
| `normal` | 304    |
| `oily`   | 309    |

These synthetic images were generated to balance the classes and add diversity to the
oily / dry / normal skin-type dataset.

---

## Training a model

The skin-type model (oily / dry / normal) can be trained from the command line.
The script applies the same face detection and cropping as the API, so the model is
trained on exactly what it will see in production.

```bash
# Train with default hyperparameters (~1-2 min on Apple Silicon, longer on CPU)
uv run --env-file .env python oily/train.py

# Hyperparameter tuning: tests 4 combinations (learning rate x unfrozen backbone blocks)
# and keeps the best validation F1
uv run --env-file .env python oily/train.py --tune

# Retraining: add labeled images (<folder>/<dry|normal|oily>/) to the train set only
uv run --env-file .env python oily/train.py --extra-data-dir path/to/new_images

# Check the train / val / test split without training
uv run python oily/train.py --dry-run
```

- **Split:** stratified 70 / 15 / 15 with a fixed seed (`--seed`, default 42); two runs give the same result.
- **Test set:** evaluated once, on the selected model only. Retraining images never enter val or test.
- **Output:** a checkpoint in `oily/models/mobilenetv2_oily_train_script.pt`, distinct from the model served by the API.

### Experiment tracking (MLflow)

Each run logs its parameters, metrics (accuracy, precision, recall, F1 per class), confusion
matrix and model in a local MLflow store (`mlflow.db`, `mlruns/`, not versioned).
The model is registered as `oily-skin-type` with the alias `challenger`.
Promoting it to `champion` is a manual decision.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Then open http://localhost:5001. Port 5001 avoids the macOS AirPlay receiver on port 5000.

### Tests

```bash
uv run pytest -q
```

Tests cover the data split, metrics, image statistics, the feedback form, the logger API
(S3 replaced by an in-memory fake), monitoring rules and retraining steps.
They need no network, GPU, dataset or model weights.

---

## Results

All models are **MobileNetV2** (transfer learning). Metrics below come from the training
notebooks (`notebooks/acne/`, `notebooks/oily/`).

### Acne detection (binary: acne / normal)

Reliable out of the box on the Kaggle acne dataset.

| Split       | Accuracy | F1 (weighted) |
|-------------|----------|---------------|
| Validation  | **0.982** | **0.982**    |

Per-class (validation): acne (precision 0.96 / recall 1.00) and normal (precision 1.00 / recall 0.97)

### Skin type (oily / dry / normal)

The first model, trained on the **raw Kaggle** skin-type dataset, performed **barely above
chance** (3 classes → random ≈ 0.33). Diagnosis: noisy, poorly framed images.

Two levers fixed it: (1) a **clean, balanced dataset generated with Gemini**, and
(2) a preprocessing step that **crops the face with MediaPipe** before classification.

| Model (test set)                     | Accuracy   | F1 (weighted) |
|--------------------------------------|------------|---------------|
| Baseline (raw Kaggle data)           | 0.297      | 0.222         |
| Notebook model (generated data + face crop, `v1`) | 0.949 | 0.949 |
| **Script model with tuning (`v2`, in production)** | **0.978** | **0.978** |

Per-class (notebook model, validation): dry (F1 0.90), normal (F1 0.88), oily (F1 0.98).

Per-class (`v2`, test): dry (F1 0.99), normal (F1 0.97), oily (F1 0.98).

The `v2` model is trained by `oily/train.py` (learning rate 1e-3, 2 backbone blocks unfrozen)
and evaluated on a fixed test set it never saw. The notebook figure is optimistic: part of
that test set was in the notebook model's training data
(see [`docs/adr/004-reentrainement-et-rollback.md`](docs/adr/004-reentrainement-et-rollback.md)).

> **Takeaway:** the gain came from **data quality and preprocessing, not from a bigger model**
> same MobileNetV2, ×3 accuracy.

---

## Business conclusions

- A recommendation is only trustworthy if the underlying diagnosis is. Acne detection (98%) and the final skin-type model (95%) are accurate enough to drive product recommendations users can rely on.
- The skin-type breakthrough came from fixing the dataset, not from a heavier architecture.
- Cost stays near zero: public datasets, open-source models, no permanent GPU, and the
  LLM served via Groq's free tier (rate-limited, sufficient for the project scope).
- Next steps: collect more real-world images to confirm generalization, add a
  dermatologist review loop, and address product cold-start in the recommender.

---

# Docker

Docker guarantees that the app runs **identically on every machine**.

> **Golden rule**: Docker is reserved for **integration** and **demo**.

## Prerequisites

Make sure Docker is running:

```bash
docker --version
docker compose version
```

---

## Container architecture

The app is made of **5 services** orchestrated by `docker-compose.yml`:

```
skinmatch/
├── docker-compose.yml     ← orchestrates the 5 containers
├── streamlit/
│   └── Dockerfile         ← Streamlit interface (port 8501)
├── acne/
│   └── Dockerfile         ← FastAPI acne detection (internal port 8000)
├── oily/
│   └── Dockerfile         ← FastAPI skin type detection (internal port 8000)
├── product/
│   └── Dockerfile         ← FastAPI product recommendation (internal port 8000)
└── logger/
    └── Dockerfile         ← FastAPI logger, writes logs to S3 (internal port 8000)
```

Each vision API (`acne`, `oily`) exposes a `POST /predict` and a `GET /health` endpoint.
The `product` API exposes `POST /recommend` and `GET /health`.
The `streamlit` service calls them by container name (internal Docker network):

| Variable          | Value (internal Docker network)  |
|-------------------|----------------------------------|
| `ACNE_API_URL`    | `http://acne:8000/predict`       |
| `OILY_API_URL`    | `http://oily:8000/predict`       |
| `PRODUCT_API_URL` | `http://product:8000/recommend`  |
| `LOGGER_URL`      | `http://logger:8000`             |

The `oily` service also receives `LOGGER_URL` to log each prediction.

Locally, the vision models (`.tflite` / checkpoints) are **baked into the images** at build time
(`acne/models/`, `oily/models/`); in production the checkpoints are downloaded from the
Hugging Face Hub (see [Deployment](#deployment)). The `product` service's Chroma vectorstore is persisted
in a **named volume** `chroma_db` (populated on first startup, ~3 min).

---

## Environment variables

Two services need credentials, and each receives only its own:

- `product`: the Groq API key, used to generate the recommendations;
- `logger`: the AWS credentials and bucket name, used to write logs to S3.

Create a `.env` file at the root from the template:

```bash
cp .env.example .env
```

Then fill in the values in `.env`:

```bash
GROQ_API_KEY=your_groq_api_key_here
AWS_ACCESS_KEY_ID=your_logger_access_key_id
AWS_SECRET_ACCESS_KEY=your_logger_secret_access_key
AWS_REGION=eu-north-1
S3_BUCKET=your_bucket_name
```

> `.env` is in `.gitignore` so it is never committed.
> `.env.example` is committed to show the structure without the values.

---

## Running

### First launch (image build, ~5-10 min)

```bash
docker compose up --build
```

> On first startup, the `product` service downloads the embedding model and builds
> the Chroma vectorstore (200 s `start_period` in the healthcheck): the recommendation
> tab may be unavailable for ~3 min.

### Subsequent launches (instant)

```bash
docker compose up
```

### Stop

```bash
# Clean stop (Ctrl+C then)
docker compose down

# Stop + remove volumes (full reset of the Chroma vectorstore)
docker compose down -v
```

---

## Accessing the services

From the host machine, each API is exposed on a distinct port:

| Service                     | URL                            | Description                     |
|-----------------------------|--------------------------------|---------------------------------|
| Streamlit (frontend)        | http://localhost:8501          | GlowUp AI user interface        |
| Acne API (FastAPI)          | http://localhost:8001          | Acne detection                  |
| — docs / health             | http://localhost:8001/docs · `/health` | Auto-generated Swagger |
| Skin type API (FastAPI)     | http://localhost:8002          | Oily/dry skin detection         |
| — docs / health             | http://localhost:8002/docs · `/health` | Auto-generated Swagger |
| Product API (FastAPI)       | http://localhost:8003          | Product recommendation (RAG)    |
| — docs / health             | http://localhost:8003/docs · `/health` | Auto-generated Swagger |
| Logger API (FastAPI)        | http://localhost:8004          | Prediction and feedback logging |
| — docs / health             | http://localhost:8004/docs · `/health` | Auto-generated Swagger |

> Note: internally, all containers communicate on port `8000`; the `8001/8002/8003/8004`
> mapping only concerns host access.

---

### For demo

```bash
docker compose up
# The app is ready at http://localhost:8501
```

---

# Deployment

Production runs on Hugging Face Spaces, one Docker Space per service
(decision record: [`docs/adr/001-hebergement-hugging-face-spaces.md`](docs/adr/001-hebergement-hugging-face-spaces.md)).

| Service        | Public URL                                   |
|----------------|----------------------------------------------|
| App (Streamlit)| https://ineslgr-glowup-app.hf.space          |
| Acne API       | https://ineslgr-glowup-acne.hf.space/docs    |
| Skin type API  | https://ineslgr-glowup-oily.hf.space/docs    |
| Product API    | https://ineslgr-glowup-product.hf.space/docs |
| Logger API     | https://ineslgr-glowup-logger.hf.space/docs  |

## Continuous integration and deployment

Every push to a branch and every pull request to `main` runs the tests
(`.github/workflows/ci.yml`). Every push to `main` runs `.github/workflows/cd.yml`:

1. **test**: the same CI workflow (`uv sync` then `pytest`);
2. **deploy** (only if tests pass): `deploy/deploy_spaces.py` uploads each service folder
   (git-tracked files only) to its Space, which rebuilds its Docker image.
   A service whose folder did not change is not rebuilt.

The workflow can also be started manually from the GitHub **Actions** tab.

Required secrets:

| Secret         | Where                                   | Used by                      |
|----------------|-----------------------------------------|------------------------------|
| `HF_TOKEN`     | GitHub repository secrets, local `.env` | deployment script            |
| `GROQ_API_KEY` | `glowup-product` Space secrets          | product recommendation (LLM) |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `S3_BUCKET` | `glowup-logger` Space secrets | S3 logging |

Manual deployment from a local clone:

```bash
uv run --env-file .env python deploy/deploy_spaces.py
```

## Logging and GDPR

The logger service is the only one holding AWS credentials
(decision record: [`docs/adr/002-journalisation-s3-via-logger.md`](docs/adr/002-journalisation-s3-via-logger.md)).
It writes to a private S3 bucket in `eu-north-1` (European Union):

| Prefix                                | Content                                                     |
|---------------------------------------|-------------------------------------------------------------|
| `predictions/<date>/<id>.json`        | skin type prediction, confidence, face detection, image statistics |
| `feedback/<id>.json`                  | user feedback and corrected label                           |
| `images/<dry\|normal\|oily>/<id>.<ext>` | user photo, **only with explicit consent**, stored under its label |

- The photo is sent only if the user ticks the consent box, and the logger rejects any photo without consent.
- Photos are deleted automatically after 90 days (S3 lifecycle rule).
- After sending feedback, the user gets a reference; "Supprimer mes données" in the app
  calls `DELETE /feedback/{id}`, which deletes the feedback and its photo.
- Logging never blocks the user: predictions are sent in the background, and the app keeps
  working if the logger is down.

## Model weights and rollback

Model weights are not stored in git. They live in the Hugging Face model repository
[`InesLgr/glowup-models`](https://huggingface.co/InesLgr/glowup-models) and are downloaded by the
acne and skin type APIs at startup. Each published version of the weights is tagged (`v1`, `v2`, …).

- Locally, the APIs use the weights in `acne/models/` or `oily/models/` when present.
- Setting `MODEL_REVISION` (a tag or commit) forces the download of that version from the Hub.

Publishing a version does not put it in production. Promotion is a human decision:

```bash
# Serve v3: sets MODEL_REVISION on the skin type Space (restart ~2 min)
# and moves the MLflow alias "champion" to the matching version
uv run --env-file .env python -m retraining.promote --tag v3

# Roll back: promote the previous tag
uv run --env-file .env python -m retraining.promote --tag v2
```

## Monitoring

`GET /monitoring` on the logger compares recent predictions with a reference set
(`logger/reference.csv`) using Evidently, and checks alert thresholds: share of drifted
columns, mean confidence, face detection rate, accuracy reported by users
(decision record: [`docs/adr/003-monitoring-evidently-a-la-demande.md`](docs/adr/003-monitoring-evidently-a-la-demande.md)).
The **Monitoring** page of the app shows the alerts, metrics and the full Evidently report.

```bash
# Rebuild the reference after promoting a new model
uv run python oily/build_reference.py --model <checkpoint.pt>

# Send simulated traffic to the skin type API (normal, dark or blurred photos)
uv run python scripts/simulate_traffic.py --mode dark -n 10
```

## Retraining (Airflow)

The `retrain_oily` DAG retrains the skin type model when at least 5 new labeled photos
have been received since the last retraining, compares it with the champion on the fixed
test set, and publishes it on the Hub if it is better
(decision record: [`docs/adr/004-reentrainement-et-rollback.md`](docs/adr/004-reentrainement-et-rollback.md)).

Airflow runs locally, outside Docker, to train on the Apple GPU:

```bash
# Install once
uv tool install "apache-airflow==3.4.0" --with-executables-from apache-airflow-core --python 3.12 \
  -c https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.12.txt

# Start (UI at http://localhost:8080, user "admin",
# password in .airflow/simple_auth_manager_passwords.json.generated)
./airflow/start.sh
```

The DAG runs daily; it can also be triggered from the UI with the `force` parameter
(train below the threshold and publish even if the challenger is not better).
Each step can be run on its own:

```bash
uv run --env-file .env python -m retraining.cli check --workdir /tmp/glowup-retrain
```

Steps: `check`, `download`, `compare`, `publish`, `mark-done`. Training itself is `oily/train.py`.
