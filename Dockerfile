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

# Run the CLI demo (pass --source/--reference and tuning flags after the image name)
ENTRYPOINT ["python", "run_demo.py"]
