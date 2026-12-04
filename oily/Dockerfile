FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 libegl1 libgles2 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Utilisateur non root (uid 1000, imposé par les Spaces Hugging Face) : il écrit dans /app et son HOME.
RUN useradd -m -u 1000 user && chown user /app
USER user
ENV HOME=/home/user

COPY --chown=user models/blaze_face_short_range.tflite ./models/blaze_face_short_range.tflite
COPY --chown=user transforms.py .
COPY --chown=user mobilenetv2.py .
COPY --chown=user predict.py .
COPY --chown=user image_stats.py .
COPY --chown=user prediction_log.py .
COPY --chown=user app.py .
COPY --chown=user models ./models

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]