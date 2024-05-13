FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        xgboost>=1.7 \
        torch>=2.0 \
        scikit-learn>=1.2 \
        shap>=0.42 \
        optuna>=3.0 \
        ruptures>=1.1 \
        pandas>=2.0 \
        numpy>=1.23 \
        PyYAML>=6.0 \
        matplotlib>=3.7 \
        scipy>=1.10 \
        pyarrow>=12.0

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/

ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN mkdir -p data/raw data/processed models/saved logs reports/shap

CMD ["python", "scripts/train.py", "--config", "configs/training.yaml"]
