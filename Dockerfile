FROM python:3.11-slim

WORKDIR /app

# Install system dependencies & git
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements & install
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Web app: FastAPI serves the site and the API. Inside a container it must
# listen on all interfaces; publish the port deliberately (-p 127.0.0.1:8000:8000).
EXPOSE 8000
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000"]
