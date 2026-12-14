# Same Python, same locked dependencies, on any machine.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

COPY . .

ENV DEEPEVAL_TELEMETRY_OPT_OUT=YES

# Default: the unit tests, which need no model. See the README for running
# the evals against Ollama on the host or against the API.
CMD ["uv", "run", "pytest"]
