FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY .streamlit/ .streamlit/
COPY app/ app/
COPY src/ src/
COPY sql/ sql/
COPY docs/ docs/
COPY data/ data/
COPY README.md .env.example ./

# Ensure database is pre-built and ready automatically on container startup (no API key required)
RUN mkdir -p database data/raw data/processed && \
    python -m src.data.generate_dummy_data --months 15 --seed 42 && \
    python -m src.database.pipeline

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
