# Use Python 3.9 slim image for smaller size
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies (minimal)
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better Docker layer caching
COPY requirements_clean.txt requirements.txt

# Install Python dependencies
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Copy project files
COPY . .

# Create necessary directories
RUN mkdir -p /app/artifacts \
    && mkdir -p /app/data \
    && mkdir -p /app/logs

# Set permissions
RUN chmod -R 755 /app

# Create non-root user
RUN groupadd -r mluser && useradd -r -g mluser mluser \
    && chown -R mluser:mluser /app
USER mluser

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import pandas, sklearn; print('OK')" || exit 1

# Default command - run API server that can execute the pipeline
CMD ["python", "api_server.py"]

# Expose port for API (if needed)
EXPOSE 8000

# Labels
LABEL maintainer="Kiran Mann" \
      version="1.0.0" \
      description="Loan Default Prediction ML Pipeline" \
      project="loan-default-prediction"