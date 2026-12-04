FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Utilisateur non root (uid 1000, imposé par les Spaces Hugging Face).
RUN useradd -m -u 1000 user && chown user /app
USER user
ENV HOME=/home/user

COPY --chown=user storage.py .
COPY --chown=user monitoring.py reference.csv ./
COPY --chown=user api.py .

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
