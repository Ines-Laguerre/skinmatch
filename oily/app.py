import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict

import torch
import uvicorn
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from huggingface_hub import hf_hub_download
from PIL import Image

# Garantit que les modules locaux (predict, transforms, mobilenetv2) sont trouvables
sys.path.insert(0, str(Path(__file__).resolve().parent))

from predict import load_model, predict_image  # noqa: E402
from prediction_log import send_prediction_log

app = FastAPI(title="Oily Prediction API")

MODEL_FILENAME = "oily/mobilenetv2_generated_dataset_oily_dry_normal_v1.pt"
MODEL_REPO = os.getenv("MODEL_REPO", "InesLgr/glowup-models")
MODEL_REVISION = os.getenv("MODEL_REVISION")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def resolve_model_path() -> Path:
    """Poids locaux en développement ; sinon le Hub, à la révision demandée (rollback)."""
    local = Path(__file__).resolve().parent / "models" / Path(MODEL_FILENAME).name
    if local.exists() and MODEL_REVISION is None:
        return local
    return Path(hf_hub_download(MODEL_REPO, MODEL_FILENAME, revision=MODEL_REVISION or "main"))


model, _metadata = load_model(str(resolve_model_path()), device=DEVICE)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    try:
        contents = await file.read()
        pil_image = Image.open(BytesIO(contents)).convert("RGB")
        result = predict_image(model, pil_image, device=DEVICE, use_face_detection=True)
        # Envoyé après la réponse : l'utilisateur n'attend jamais le logger.
        background_tasks.add_task(send_prediction_log, result, pil_image)
        return {
            "model": "oily",
            "prediction": result["class"],
            "confidence": result["confidence"],
            "face_detected": result["face_detected"],
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference error: {e}")


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)