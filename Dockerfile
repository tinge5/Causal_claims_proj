# The agent's web app (main.py). Build from the repo root:  docker build -t causal-agent .
# Settings (GEMINI_API_KEY, GEMINI_MODEL, MCP_SERVERS_JSON, optional DEMO_TOKEN) come from the
# environment: compose passes them from .env, and Azure from the app's settings and secrets.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Copy only the agent's code, so .env (secrets) never ends up inside the image.
COPY agent.py guardrails.py mcp_client.py server.py main.py ./
ENV PYTHONUNBUFFERED=1 PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
