FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --timeout=200 --retries=5 -r requirements.txt

# Utilisateur non root (uid 1000, imposé par les Spaces Hugging Face) : il écrit dans /app et son HOME.
RUN useradd -m -u 1000 user && chown user /app
USER user
ENV HOME=/home/user
# Créé ici pour qu'un volume vide monté dessus appartienne à l'utilisateur, et non à root.
RUN mkdir -p /app/chroma_db

COPY --chown=user app.py .
COPY --chown=user ingest.py .
COPY --chown=user retriever.py .
COPY --chown=user french_brands.py .
COPY --chown=user data ./data

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
