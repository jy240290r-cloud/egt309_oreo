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

# ---- Agent: Hermes Agent coding helper ----------------------------------------
# Same Python and libraries as the pipeline, so the agent tests code exactly as
# the pipeline runs it. The project folder is linked in at /workspace at run time
# (see docker-compose.yml), so no project code is copied here.
#   docker compose run --rm --build agent
FROM base AS agent
# git: Hermes needs it for the repo; curl/xz-utils: the installer's downloads.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl ca-certificates xz-utils \
    && rm -rf /var/lib/apt/lists/*
# Hermes cannot be installed with pip; its official installer brings its own
# Python 3.14 and tools, separate from the project's Python 3.11.
ARG HERMES_CHANNEL=stable
ENV HERMES_HOME=/root/.hermes
RUN curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh -o /tmp/install.sh \
    && bash /tmp/install.sh --non-interactive --skip-browser --skip-computer-use \
        --channel "${HERMES_CHANNEL}" --dir /opt/hermes-agent \
    && rm /tmp/install.sh
ENV PATH="/root/.local/bin:${PATH}"
WORKDIR /workspace
# The start-up script lives in the linked project folder (agent/ is not copied
# into images, see .dockerignore).
ENTRYPOINT ["bash", "/workspace/agent/entrypoint.sh"]
CMD ["hermes"]

# ---- Dev: Jupyter Lab (last stage, so a plain `docker build .` gives this) ----
FROM base AS dev
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]