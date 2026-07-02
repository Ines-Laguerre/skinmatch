# Technical architecture — GlowUp AI

## Overview

GlowUp AI is split into **4 containerized microservices**, orchestrated by
`docker-compose.yml`. A Streamlit interface calls three FastAPI services, each
responsible for one business sub-problem.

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
```

## Services

| Service | Role | Stack | Endpoints | Model |
|---------|------|-------|-----------|-------|
| `streamlit` | UI, orchestrates the user journey | Streamlit | — | — |
| `acne` | Acne detection (binary) | FastAPI, PyTorch, OpenCV, MediaPipe | `POST /predict`, `GET /health` | fine-tuned MobileNetV2 (`acne_normal`) |
| `oily` | Skin-type detection (oily / dry / normal) | FastAPI, PyTorch, OpenCV, MediaPipe | `POST /predict`, `GET /health` | fine-tuned MobileNetV2 (`oily_dry_normal`) |
| `product` | Product recommendation + routine | FastAPI, ChromaDB, SentenceTransformers, Groq | `POST /recommend`, `GET /health` | `all-MiniLM-L6-v2` (embeddings) + LLaMA 3.3 70B (via Groq) |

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
- **LLM via Groq (LLaMA 3.3 70B)**: natural-language explanations and a warm, written
  routine; the **free tier** is enough for the project scope.
- **Docker / docker-compose**: reproducible environment on any machine (deployment
  criterion), one-command startup for the demo.

## Persistence

- The **vision models** (`.pt`) and **face-detection models** (`.tflite`) are copied
  into the images at build time (`acne/models/`, `oily/models/`).
- The **Chroma vectorstore** is built on the `product` service's first startup (via
  the FastAPI `lifespan`) and persisted in the named volume `chroma_db`.
- **No user data is persisted** (see `docs/rgpd.md`).

## Ports

| Service | Internal port | Host port |
|---------|---------------|-----------|
| streamlit | 8501 | 8501 |
| acne | 8000 | 8001 |
| oily | 8000 | 8002 |
| product | 8000 | 8003 |
