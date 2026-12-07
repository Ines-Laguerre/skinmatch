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
| **Storage limitation** | The photo sent for analysis is processed in memory and never saved. A photo is kept only if the user explicitly consents (for retraining), and is deleted automatically after 90 days. |
| **Integrity & confidentiality** | Inference runs server-side within the Docker network; no secret is committed (`.env` is git-ignored). |

## Measures implemented in the code

- **Analysis without persistence.** The `acne` and `oily` services read the uploaded file
  in memory, run inference and return only the predicted labels.
- **Prediction logs without the image.** For each skin type prediction, the logger stores
  the predicted class, the confidence, whether a face was detected and aggregate image
  statistics (brightness, contrast, sharpness, mean colors). These do not allow the face
  to be reconstructed.
- **Photo stored only with explicit consent.** In the feedback form, a dedicated checkbox
  explains that the photo will be used to improve the model and deleted after 90 days.
  Without it, the app does not send the photo, and the logger rejects any photo whose
  payload says `image_consent: false`.
- **Single holder of credentials.** Only the logger service holds the AWS keys. The bucket
  is private, encrypted at rest, in `eu-north-1` (European Union), and the IAM user is
  limited to this bucket. The local retraining pipeline uses the same key
  (see `docs/adr/004-reentrainement-et-rollback.md`).
- **The photo never reaches the LLM.** The `product` service, and therefore Groq, receives
  only the derived labels and the user's preferences.
- **Secrets management.** Keys are provided through a git-ignored `.env` file locally and
  through Hugging Face Space secrets in production; `.env.example` documents the variables.

## Third parties (sub-processors)

- **Hugging Face** (hosting of the services).
- **AWS S3** (storage of logs and consented photos, European Union region).
- **Groq** (LLM inference): receives a text profile (skin type, acne flag, preferences)
  and product descriptions. **No image and no identifying data** are transmitted.

## User rights

- **Erasure:** after sending feedback, the user gets a reference. Entering it in
  "Supprimer mes données" deletes the feedback and the photo (`DELETE /feedback/{id}`).
- **Withdrawal of consent:** same mechanism; no photo is kept without a new consent.
- No account, name or e-mail is collected.

## Residual risks & recommended measures

- **Medical disclaimer:** the result is indicative and not a medical diagnosis; this should
  be stated under the results in the app.
- **Generated-data bias:** the skin-type model was largely trained on AI-generated images;
  performance across skin tones has not been measured (see `docs/cahier_des_charges.md`).
- **Reference loss:** a user who loses their reference cannot request deletion; the
  90-day automatic deletion still applies.
