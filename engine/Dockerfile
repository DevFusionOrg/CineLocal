FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml .python-version ./
RUN uv sync --no-dev --frozen || uv sync --no-dev

COPY src ./src

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000

CMD ["uvicorn", "cinelocal_engine.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
