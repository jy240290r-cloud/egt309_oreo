# One Dockerfile, two images (called "targets"). Both start from the same base,
# so they use the same Python version and the same libraries.
#
#   dev      -> Jupyter Lab for development   (docker compose up)
#   pipeline -> runs the whole ML pipeline    (docker compose run --rm pipeline)

# ---- Base: Python + libraries ------------------------------------------------
FROM python:3.11-slim AS base
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
# Install libraries first: Docker caches this step, so code changes rebuild fast.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Pipeline: the code is copied INTO the image -----------------------------
FROM base AS pipeline
COPY . .
# ENTRYPOINT means extra arguments are passed to run.sh, for example:
#   docker compose run --rm pipeline --no-tune
ENTRYPOINT ["bash", "run.sh"]

# ---- Dev: Jupyter Lab (last stage, so a plain `docker build .` gives this) ----
FROM base AS dev
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]