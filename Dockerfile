FROM python:3.13-slim
WORKDIR /srv

# Libraries first: Docker reuses this slow layer when only our own code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Put the model inside the image, so the app starts without downloading anything.
COPY scripts/download_models.py scripts/
RUN python scripts/download_models.py

COPY app app
COPY data/index data/index

# Do not run as the administrator user.
RUN useradd --no-create-home runner
USER runner

# Hosting services tell us which port to use through $PORT.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
