import re

def clean_text(text: str) -> str:
    """Cleans text by removing extra spaces, newlines, and unwanted characters."""
    text = re.sub(r'\s+', ' ', text)  # replace multiple spaces/newlines with one space
    return text.strip()

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    """Split text into chunks with overlap for embeddings."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks
