# Same Python version as training, so the pickled model loads safely
FROM python:3.14-slim

WORKDIR /app

# Install dependencies first: Docker caches this layer, so rebuilds
# are fast when only your code changes
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy only what the API needs
COPY src/ src/
COPY api/ api/
COPY models/model.pkl models/feature_defaults.json models/
COPY reports/final_metrics.json reports/

EXPOSE 8000

# 0.0.0.0 = accept connections from outside the container
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]