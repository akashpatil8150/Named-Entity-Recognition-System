# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    PORT=7860

# Copy requirements first for better Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Download NLTK data at build time
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"

# Copy application files
COPY . .

# Pre-download Flair model at build time to avoid cold-start delays
RUN python -c "from flair.models import SequenceTagger; SequenceTagger.load('flair/ner-english-fast')" || echo "Model will be downloaded at runtime"

# Expose port 7860 (Hugging Face Spaces default)
EXPOSE 7860

# Run the Flask app
CMD ["python", "app.py"]
