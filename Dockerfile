# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile
# Builds a container image that:
#   1. Starts from an official slim Python 3.11 base
#   2. Installs all Python dependencies
#   3. Copies application code + trained model
#   4. Runs the Flask app via gunicorn (production WSGI server)
#
# Why python:3.11-slim?
#   - 'slim' variants have only essential OS packages → smaller image (~50 MB
#     base vs ~900 MB for the full image), faster pulls, smaller attack surface.
#   - We pin to 3.11 for reproducibility; our requirements.txt is tested on it.
#
# Why NOT use python:3.14?
#   - As of this writing several wheels (pre-compiled packages) are not yet
#     available for 3.14 on Linux/arm64, which would force slow from-source
#     compilation inside Docker. 3.11 is the current stable LTS choice.
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: Base image ───────────────────────────────────────────────────────
FROM python:3.11-slim

# ── Metadata labels (optional but good practice) ──────────────────────────────
LABEL maintainer="student"
LABEL description="Olivetti Face Classifier – Flask + DecisionTreeClassifier"

# ── Set working directory inside the container ────────────────────────────────
# All subsequent COPY / RUN commands will be relative to /app.
WORKDIR /app

# ── Install OS-level build dependencies, then clean up ───────────────────────
# We need libgomp1 for joblib's parallel backend.
# '&& rm -rf /var/lib/apt/lists/*' removes the apt cache to keep the
# image small (every RUN layer is cached, so keeping it separate would bloat).
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# ── Copy requirements first (layer-cache optimisation) ───────────────────────
# Docker caches each layer. If only app code changes, it won't reinstall
# packages — it reuses the cached pip layer. This makes rebuilds much faster.
COPY requirements.txt .

# ── Install Python dependencies ───────────────────────────────────────────────
# --no-cache-dir: don't store pip's download cache inside the image layer.
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy application source code ──────────────────────────────────────────────
# We copy code AFTER pip install so code changes don't invalidate the
# expensive pip layer.
COPY train.py       .
COPY test.py        .
COPY app.py         .
COPY templates/     ./templates/

# ── Train the model inside the container at build time ────────────────────────
# This bakes savedmodel.pth into the image so every container that starts
# from this image already has the trained model — no external volume needed.
RUN python train.py

# ── Expose the port Flask / gunicorn will listen on ───────────────────────────
# EXPOSE is documentation — it tells users which port the app uses.
# The actual port binding happens at 'docker run -p' or in K8s service.
EXPOSE 5000

# ── Default environment variables ─────────────────────────────────────────────
ENV MODEL_PATH=savedmodel.pth
ENV FLASK_ENV=production

# ── Start the application ─────────────────────────────────────────────────────
# gunicorn is a production-grade WSGI server (Flask's built-in server is
# single-threaded and not meant for production).
#   -w 2          → 2 worker processes (handles concurrent requests)
#   -b 0.0.0.0:5000 → listen on all interfaces, port 5000
#   app:app       → the 'app' object inside 'app.py'
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:5000", "app:app"]
