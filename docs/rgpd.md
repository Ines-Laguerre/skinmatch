# GDPR compliance — GlowUp AI

## Data processed

GlowUp AI processes a **face photo** uploaded by the user. Under the GDPR, an image
of a face used to analyze a person's characteristics is a **special category of
personal data** (Article 9 — biometric / health-adjacent data), which requires
reinforced protection.

Derived data during a session:
- `skin_type` (oily / dry / normal) — inferred label
- `acne` (boolean) — inferred label
- user preferences (budget, brand origin, formulation) — non-personal

## Legal basis

Processing is based on the **explicit consent** of the user (Art. 6.1.a and Art. 9.2.a),
given before uploading the photo, for a single purpose: producing a skincare diagnosis
and recommendation.

## Principles applied

| Principle | How it is implemented |
|-----------|-----------------------|
| **Purpose limitation** | The photo is used only for the skin diagnosis; no other use. |
| **Data minimization** | Only the photo is required; no name, email, or account. |
| **Storage limitation** | The photo is processed **in memory and never written to disk** or to a database. |
| **Integrity & confidentiality** | Inference runs server-side within the Docker network; no secret is committed (`.env` is git-ignored). |

## Measures implemented in the code

- **No persistence of the photo.** The `acne` and `oily` services read the uploaded
  file into memory (`await file.read()`), run inference, and return only the predicted
  labels. The image is never saved.
- **The photo never leaves the analysis pipeline.** The `product` service — and
  therefore the external LLM (Groq) — receives **only** the derived labels
  (`skin_type`, `acne`) and the user's preferences, **not the image**. No face data is
  sent to any third party.
- **No user database.** The Chroma vectorstore holds only the **public product
  catalog** (Kaggle datasets), which contains no personal data.
- **Secrets management.** The Groq API key is provided via a git-ignored `.env`
  file; `.env.example` documents the structure without values.

## Third parties (sub-processors)

- **Groq** (LLM inference): receives a text profile (skin type, acne flag,
  preferences) and product descriptions to generate explanations. **No image and no
  identifying data** are transmitted.

## User rights

Because no personal data is stored, there is nothing to retain, rectify, or delete
after a session ends. The user controls the only input (their photo) and can stop at
any time; closing the session removes the in-memory image.

## Residual risks & recommended measures

- **Explicit consent notice**: add a clear consent checkbox/notice in the Streamlit UI
  **before** the upload step, stating the purpose and the no-storage policy.
- **In-transit encryption**: serve the app over HTTPS in production (the local demo
  runs over the internal Docker network / localhost).
- **Generated-data bias**: the skin-type model was partly trained on AI-generated
  images; predictions are indicative and **not a medical diagnosis** — this disclaimer
  should be shown to the user.
