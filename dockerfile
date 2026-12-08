
FROM python:3.11-slim

# Environment Variables
# Prevents Python from writing pyc files and keeps logs unbuffered
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Streamlit specific env vars to run headless
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# System Dependencies
# We need build-essential for compiling some python packages (if wheels aren't available)
# git is sometimes needed by pip to install dependencies directly from GitHub
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

#  Set Working Directory
WORKDIR /app

#  Install Python Dependencies
# Copying requirements first takes advantage of Docker's layer caching.
# If requirements.txt hasn't changed, Docker won't re-install them on rebuild.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

#  Pre-download the CrossEncoder Model (Optional but Highly Recommended)
# This bakes the reranker model into the image so it doesn't download 
# 100MB+ every time the container starts.
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Copy Application Code
COPY . .

# Expose Port
EXPOSE 8501

# Healthcheck (Optional, but good practice)
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

#  Run the Application
CMD ["streamlit", "run", "app.py"]