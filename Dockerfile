# DELPHINUS v1.1.0 — multi-stage: build the React bundle, then serve API+UI.
#   docker build -t delphinus:1.1.0 .
#   docker run -p 8000:8000 delphinus:1.1.0
# Public deployments: docker run -e DELPHINUS_PUBLIC_DEMO=1 -p 8000:8000 …

# --- stage 1: frontend build ---
FROM node:20-slim AS webbuild
WORKDIR /build
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# --- stage 2: python runtime ---
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# application code (large data/checkpoints are dockerignored)
COPY api/ ./api/
COPY datasets/ ./datasets/
COPY feature_extraction/ ./feature_extraction/
COPY models/ ./models/
COPY preprocessing/ ./preprocessing/
COPY search_engine/ ./search_engine/
COPY run.py ./
COPY --from=webbuild /build/dist ./web/dist
RUN mkdir -p data/uploads data/hitl && useradd -m -u 10001 delphinus \
    && chown -R delphinus:delphinus /app
USER delphinus
EXPOSE 8000
CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "8000"]
