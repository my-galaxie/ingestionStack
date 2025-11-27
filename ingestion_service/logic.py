from typing import List
import io
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

class EmbeddingModel:
    def __init__(self):
        # Load model once at startup
        # Using a lightweight model for efficiency
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def embed(self, text: str) -> List[float]:
        return self.model.encode(text).tolist()

def parse_pdf(file_bytes: bytes) -> str:
    """Extracts text from a PDF file."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text
    except Exception as e:
        print(f"Error parsing PDF: {e}")
        return ""

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Splits text into chunks of `chunk_size` characters with `overlap`.
    """
    if not text:
        return []
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        
        # Move forward by chunk_size - overlap
        # If we are at the end, break
        if end >= text_len:
            break
            
        start += (chunk_size - overlap)
        
    return chunks
