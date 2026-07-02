# Project timetable — GlowUp AI

Milestones below are reconstructed from the project's git history
(first commit 2026-04-01, MVP late April, soutenance prep through July 2026).

## Milestones

| Phase | Dates (2026) | Deliverables |
|-------|--------------|--------------|
| **1 — Framing & structure** | Apr 1 → Apr 7 | Problem framing, repo & folder structure, initial dataset exploration |
| **2 — Data collection & EDA** | Apr 7 → Apr 15 | Kaggle datasets (skin types, acne, products), exploratory analysis, product-catalog cleaning, uv/Docker setup |
| **3 — Vision models (baseline)** | Apr 15 → Apr 17 | First oily/dry/normal training, MediaPipe face cropping, acne model, first Streamlit app (MVP) |
| **4 — Data-quality pivot** | Apr 20 → Apr 21 | Full MVP, acne connected to Streamlit; **Gemini-generated dataset** + retrained skin-type model (test accuracy 0.30 → 0.95) |
| **5 — RAG & recommendation** | Apr (product service) | Product ingestion into Chroma, semantic retrieval + business filters, Groq explanation & routine |
| **6 — UX / UI** | Apr 21 → Apr 23 | Streamlit redesign, end-to-end integration of the 3 services via docker-compose |
| **7 — Polish & soutenance prep** | Apr 23 → Jul 2 | Documentation, results consolidation, deliverables for the certification |

## Key decision points

- **Apr 21 — Data-quality pivot.** The baseline skin-type model (raw Kaggle data)
  performed barely above chance. Decision: generate a clean, balanced dataset with
  Gemini and add MediaPipe face cropping → the decisive quality gain of the project.
- **Product recommendation via RAG** rather than a trained classifier, to keep the
  catalog editable without retraining.

## Realism notes

- The team worked with **uv** for a reproducible environment from Phase 2, and
  **Docker** for integration from Phase 6 — reducing "works on my machine" friction.
- Phases 3–5 overlapped (vision and product tracks ran in parallel across branches,
  visible in the pull-request history).

> Dates are indicative, derived from commit dates; adjust if the official project
> calendar differs.
