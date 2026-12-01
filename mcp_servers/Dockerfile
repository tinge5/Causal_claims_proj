# One image for both MCP servers. SERVER picks which one starts: statistics (default) or pubmed.
# Build context is the mcp_servers/ folder:  docker build -t causal-mcp mcp_servers
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONUNBUFFERED=1 SERVER=statistics
CMD ["sh", "-c", "exec python ${SERVER}_server.py"]
