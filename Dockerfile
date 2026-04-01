# ── Base image ────────────────────────────────────────────────────────────
FROM python:3.11-slim

# ── System dependencies (ffmpeg for pydub audio conversion) ───────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── App source ────────────────────────────────────────────────────────────
COPY app.py .

# ── HF Spaces runs as a non-root user; expose the expected port ───────────
EXPOSE 7860

# ── Entrypoint ────────────────────────────────────────────────────────────
CMD ["python", "app.py"]
