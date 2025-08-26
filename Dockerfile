FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps for PyMuPDF and FAISS
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install -U pip && pip install -r requirements.txt

COPY backend ./backend
COPY ui ./ui
COPY .env.example ./.env
RUN mkdir -p data sample_pdfs

EXPOSE 8000 8501

# Start both API and Streamlit
CMD sh -c "uvicorn backend.main:app --host 0.0.0.0 --port 8000 & streamlit run ui/app.py --server.port 8501 --server.address 0.0.0.0"
