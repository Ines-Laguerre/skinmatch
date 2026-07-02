# Budget — GlowUp AI

## Principle

The project was designed to run at **near-zero cost**: public datasets, open-source
models, CPU-only training, and an LLM served through a free tier. No permanent GPU or
managed cloud service is required.

## Cost breakdown (project / demo scope)

| Item | Choice | Cost |
|------|--------|------|
| Datasets | Public Kaggle datasets + AI-generated images (Gemini free usage) | 0 € |
| Vision models | MobileNetV2 (open-source, transfer learning), trained on CPU | 0 € |
| Face detection | MediaPipe BlazeFace (open-source, `.tflite`) | 0 € |
| Embeddings | `all-MiniLM-L6-v2` via SentenceTransformers (open-source, local) | 0 € |
| Vector store | ChromaDB (open-source, local volume) | 0 € |
| LLM | Groq — LLaMA 3.3 70B, **free tier** (rate-limited) | 0 € |
| Runtime | Docker on a local machine (CPU) | 0 € |
| **Total** | | **≈ 0 €** |

## Why it stays cheap

- **Data quality over model size**: the skin-type accuracy jump (test 0.30 → 0.95)
  came from cleaning/generating data and adding face cropping, not from a heavier
  model — so training remains feasible on CPU.
- **RAG instead of a trained recommender**: no training cost for recommendations, and
  the catalog can grow without re-training.
- **Free-tier LLM**: Groq's free developer tier covers the demo's request volume;
  paid usage would only start beyond those rate limits.

## Indicative cost if moved to production

These are **estimates** for scaling beyond the free tier, not current spend:

| Item | Driver | Order of magnitude |
|------|--------|--------------------|
| LLM (Groq on-demand) | Per-million-token pricing, 2 calls per recommendation | scales with traffic; batching / caching would reduce it |
| Hosting | Small CPU VM or container platform for 4 services | low monthly cost |
| Storage | Chroma volume (product catalog only) | negligible |
| GPU | Optional, only to speed up retraining | on-demand only |

## Optimization levers already in place

- CPU-only inference (MobileNetV2 is light enough).
- A single main product + one routine per request limits LLM calls.
- Chroma persisted in a volume → the index is built once, not on every startup.
