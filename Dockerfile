# Small image: runs the API with the keyword FakeLLM by default (FAKE_LLM=1).
# For the real Qwen model, build with --build-arg REQS=requirements.txt and set FAKE_LLM=0 (needs more memory/GPU).
FROM python:3.11-slim

ARG REQS=requirements-api.txt
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FAKE_LLM=1 AGENT_DB=/data/agent_state.db

COPY requirements-api.txt requirements.txt ./
RUN pip install --no-cache-dir -r ${REQS}

COPY *.py ./
RUN mkdir -p /data && useradd --create-home appuser && chown appuser /data
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
