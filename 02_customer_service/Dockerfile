FROM python:3.11-slim
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv==0.13.10 && uv sync --frozen --no-dev --extra ui --no-install-project
COPY . .
EXPOSE 8520 8521
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8520"]
