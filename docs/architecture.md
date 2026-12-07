# Technical architecture — GlowUp AI

## Overview

GlowUp AI is split into **5 containerized services**: a Streamlit interface, three
FastAPI services, each responsible for one business sub-problem, and a logger service
that writes to S3. Locally they run with `docker-compose.yml`; in production each one is
a Hugging Face Docker Space (see [ADR 001](adr/001-hebergement-hugging-face-spaces.md)).
The MLOps pipeline around them is described in [MLOps pipeline](#mlops-pipeline).

```
                    ┌─────────────────────────┐
                    │   Streamlit (frontend)   │  :8501
                    │   upload photo + prefs   │
                    └───────────┬─────────────┘
                                │ HTTP (internal Docker network)
          ┌─────────────────────┼─────────────────────┐
          ▼                     ▼                     ▼
   ┌────────────┐        ┌────────────┐        ┌──────────────┐
   │  acne API  │        │  oily API  │        │ product API  │
   │  :8001     │        │  :8002     │        │  :8003       │
   │ MobileNetV2│        │ MobileNetV2│        │ Chroma + RAG │
   │ + MediaPipe│        │ + MediaPipe│        │ + Groq (LLM) │
   └────────────┘        └────────────┘        └──────┬───────┘
                                                       │
                                               ┌───────▼───────┐
                                               │ Chroma (volume)│
                                               │   chroma_db    │
                                               └───────────────┘

   oily API (prediction logs) and Streamlit (feedback, consented photos)
                                │
                                ▼
                       ┌────────────────┐        ┌──────────────┐
                       │  logger API    │ ─────▶ │  AWS S3      │
                       │  :8004         │        │  (eu-north-1)│
                       │  Evidently     │        └──────────────┘
                       └────────────────┘
```

Text alternative: Streamlit calls the acne, oily and product APIs. The product API reads
the Chroma product index and calls the Groq LLM. The oily API sends each prediction to
the logger API, and Streamlit sends user feedback and, with consent, the photo. The
logger is the only service writing to S3.

## Services

| Service | Role | Stack | Endpoints | Model |
|---------|------|-------|-----------|-------|
| `streamlit` | UI, orchestrates the user journey | Streamlit | — | — |
| `acne` | Acne detection (binary) | FastAPI, PyTorch, OpenCV, MediaPipe | `POST /predict`, `GET /health` | fine-tuned MobileNetV2 (`acne_normal`) |
| `oily` | Skin-type detection (oily / dry / normal) | FastAPI, PyTorch, OpenCV, MediaPipe | `POST /predict`, `GET /health` | fine-tuned MobileNetV2 (`oily_dry_normal`) |
| `product` | Product recommendation + routine | FastAPI, ChromaDB, SentenceTransformers, Groq | `POST /recommend`, `GET /health` | `all-MiniLM-L6-v2` (embeddings) + `openai/gpt-oss-120b` (via Groq) |
| `logger` | Logging to S3, feedback, GDPR deletion, monitoring | FastAPI, boto3, Evidently | `POST /prediction`, `POST /feedback`, `DELETE /feedback/{id}`, `GET /monitoring`, `GET /health` | — |

Full API guide: [`api.md`](api.md).

## Data flow (user journey)

1. The user uploads a photo in Streamlit and sets their preferences
   (budget, French brand, vegan/bio/clean, product type).
2. Streamlit sends the image to the `acne` and `oily` APIs (`POST /predict`).
   - Each service **crops the face with MediaPipe** (BlazeFace) then classifies
     with its MobileNetV2.
3. Streamlit aggregates the results (`skin_type`, `acne: bool`) + preferences and
   calls `product` (`POST /recommend`).
   - `product` builds a semantic query, searches **ChromaDB** (business filters via
     `where`), selects the main product, builds a morning/evening routine, then calls
     **Groq** to generate the explanation and the written routine.
4. Streamlit displays: diagnosis + recommended product + personalized routine.
5. In the background, the `oily` API sends the prediction and image statistics (never the
   image) to the `logger`. If the user gives feedback, Streamlit sends it to the logger,
   with the photo only if the user ticked the consent box.

## Technical choices and rationale

- **Microservices over a monolith**: dependency isolation (heavy PyTorch on the
  vision side vs. Chroma/embeddings on the product side), independent scalability,
  ability to swap a model without rebuilding everything.
- **MobileNetV2 (transfer learning)**: lightweight architecture, trainable on CPU,
  sufficient for the task (see results docs). The performance gain came from
  **data quality**, not model size.
- **MediaPipe / BlazeFace**: face cropping before classification → reduces background
  noise and aligns inference with the training preprocessing.
- **RAG (Chroma + embeddings) over a product classifier**: the catalog can evolve
  without retraining, semantic search handles free-form preferences, and business
  filters (`is_french`, `price_band`, `is_vegan`…) are applied via `where` clauses on
  the metadata.
- **LLM via Groq (`openai/gpt-oss-120b`)**: natural-language explanations and a warm,
  written routine; the **free tier** is enough for the project scope. LLaMA 3.3 70B, used
  at the demo day, was retired by Groq.
- **Docker / docker-compose**: reproducible environment on any machine (deployment
  criterion), one-command startup for the demo.

## Persistence

- The **vision models** (`.pt`) are downloaded at startup from the Hugging Face model
  repository `InesLgr/glowup-models`, at the tag set by `MODEL_REVISION`; locally, the
  files in `acne/models/` and `oily/models/` are used when present.
- The **Chroma vectorstore** is built on the `product` service's first startup (via
  the FastAPI `lifespan`) and persisted in the named volume `chroma_db`.
- **User data** (prediction logs, feedback, consented photos) is stored only in S3, by
  the logger (see [`rgpd.md`](rgpd.md)).

## Ports

| Service | Internal port | Host port |
|---------|---------------|-----------|
| streamlit | 8501 | 8501 |
| acne | 8000 | 8001 |
| oily | 8000 | 8002 |
| product | 8000 | 8003 |
| logger | 8000 | 8004 |

## MLOps pipeline

```mermaid
flowchart LR
    dev[Developer push / pull request] --> ci[GitHub Actions CI: pytest]
    ci -->|merge on main| cd[CD: deploy changed services]
    cd --> spaces[Hugging Face Spaces: app, acne, oily, product, logger]
    spaces -->|predictions, feedback, consented photos| logger[Logger API]
    logger --> s3[(S3 bucket)]
    logger -->|GET /monitoring: Evidently drift + alerts| monitoring[Monitoring page]
    airflow[Airflow DAG retrain_oily, daily or manual] -->|check: 5 new photos?| logger
    airflow -->|download photos| s3
    airflow --> train[train.py on Apple GPU]
    train --> mlflow[(MLflow registry: challenger)]
    mlflow -->|compare F1 on fixed test set| publish[Publish weights as tag vN]
    publish --> hub[(Hugging Face model repo)]
    human[Human decision: promote or roll back] -->|MODEL_REVISION=vN, alias champion| spaces
    hub -->|weights at startup| spaces
```

Text alternative: a push or pull request runs the tests in GitHub Actions. A merge on
`main` deploys the changed services to Hugging Face Spaces. In production, predictions,
feedback and consented photos go through the logger to S3. The logger's monitoring route
computes data drift with Evidently and the alerts shown on the Monitoring page. Every day,
or on demand, the Airflow DAG checks whether at least 5 new labeled photos have arrived,
downloads them, retrains the model, registers it in MLflow as challenger, compares it with
the champion on a fixed test set and, if it is better, publishes its weights on the Hugging
Face model repository under a new tag. Putting it in production, or rolling back, is a
human decision: one command changes the tag served by the skin type API and moves the
MLflow champion alias.

Decision records: [CI/CD and hosting](adr/001-hebergement-hugging-face-spaces.md),
[logging](adr/002-journalisation-s3-via-logger.md),
[monitoring](adr/003-monitoring-evidently-a-la-demande.md),
[retraining and rollback](adr/004-reentrainement-et-rollback.md).
