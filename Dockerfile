FROM python:3.12.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt ./

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.16.0+cpu" \
    && pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY app.py ./
COPY models ./models
COPY database/snapshots ./database/snapshots

RUN python -c "from src.database import create_database; create_database()" \
    && mkdir -p /app/results

EXPOSE 8000 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
