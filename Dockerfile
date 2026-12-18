# Always-on image for the signal bot: the supervisor keeps the engine and the
# dashboard/agents server running 24/7 and alerts on Telegram if either stops.
FROM python:3.10-slim

WORKDIR /app

# Install deps first for layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code.
COPY . .

# Dashboard / health endpoint.
EXPOSE 5050

# The supervisor is the single entry point — it launches BOTH processes and
# babysits them. Do not also run them separately (single-instance lock).
CMD ["python", "-m", "src.supervisor"]
