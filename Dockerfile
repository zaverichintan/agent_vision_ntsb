# docagent: the agent, its UI and its command-line tools. Models are served by Ollama (see compose.yaml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HUB_OFFLINE=1 \
    HOME=/tmp

WORKDIR /app

# dependencies first, so a code change does not reinstall them
COPY pyproject.toml ./
COPY src ./src
RUN pip install ".[ui,dev]"

COPY scripts ./scripts
COPY tests ./tests
COPY .flake8 ./
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 755 /usr/local/bin/entrypoint.sh

# data/, eval/, artifacts/, outputs/ and traces/ are mounted from the host (compose.yaml),
# so results, traces and the model-call cache outlive the container
EXPOSE 7860
ENTRYPOINT ["entrypoint.sh"]
CMD ["python", "scripts/app.py"]
