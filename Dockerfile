FROM python:3.9-slim

WORKDIR /app

# Install system dependencies (needed for compiling certain packages)
RUN apt-get update && apt-get install -y \
    build-essential \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install PyTorch (CPU version is faster to install for local dev, unless you need GPU in Docker)
# If you need GPU, we should use a nvidia/cuda base image. 
# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# Here we install the standard packages from requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Run the main script
CMD ["python", "main.py"]
