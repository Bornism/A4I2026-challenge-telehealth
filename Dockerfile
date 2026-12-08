FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PORT=8080 \
    PYTHONPATH="/workspace:/workspace/agent:/workspace/app:${PYTHONPATH}"

WORKDIR /workspace

# Install system dependencies if any needed (e.g. curl for health check)
RUN apt-get update && apt-get install -y --no-install-recommends     curl     && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy entire repository (including agent/ and app/)
COPY . .

EXPOSE 8080

ENTRYPOINT ["sh", "-c", "streamlit run app/app.py --server.port=${PORT} --server.address=0.0.0.0 --server.enableCORS=false --server.enableXsrfProtection=false --browser.gatherUsageStats=false"]
