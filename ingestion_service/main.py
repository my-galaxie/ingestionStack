from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn
from logic import EmbeddingModel, parse_pdf, chunk_text

# --- Data Models ---
class ProcessRequest(BaseModel):
    text: str

class Chunk(BaseModel):
    text: str
    vector: List[float]
    metadata: Dict[str, Any]

class ProcessResponse(BaseModel):
    chunks: List[Chunk]

class EmbedRequest(BaseModel):
    text: str

class EmbedResponse(BaseModel):
    vector: List[float]

# --- App Setup ---
app = FastAPI(title="Ingestion Service (Person B)")

# Global model instance
model = None

@app.on_event("startup")
async def startup_event():
    global model
    print("Loading Embedding Model...")
    model = EmbeddingModel()
    print("Model Loaded.")

# --- Endpoints ---

@app.post("/process/file", response_model=ProcessResponse)
async def process_file(file: UploadFile = File(...)):
    """
    Accepts a file (PDF), extracts text, chunks it, and returns chunks with vectors.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported for now.")
    
    try:
        # 1. Read file
        content = await file.read()
        
        # 2. Extract Text
        text = parse_pdf(content)
        if not text.strip():
             raise HTTPException(status_code=400, detail="Could not extract text from PDF.")

        # 3. Chunk Text
        # Requirement: 500 chars with 50 overlap
        text_chunks = chunk_text(text, chunk_size=500, overlap=50)
        
        # 4. Generate Vectors & Response
        response_chunks = []
        for i, chunk in enumerate(text_chunks):
            vector = model.embed(chunk)
            response_chunks.append({
                "text": chunk,
                "vector": vector,
                "metadata": {
                    "source": file.filename,
                    "chunk_index": i
                }
            })
            
        return {"chunks": response_chunks}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/process/text", response_model=ProcessResponse)
async def process_text(request: ProcessRequest):
    """
    Accepts raw text, chunks it, and returns chunks with vectors.
    """
    try:
        text_chunks = chunk_text(request.text, chunk_size=500, overlap=50)
        response_chunks = []
        for i, chunk in enumerate(text_chunks):
            vector = model.embed(chunk)
            response_chunks.append({
                "text": chunk,
                "vector": vector,
                "metadata": {
                    "source": "raw_text",
                    "chunk_index": i
                }
            })
        return {"chunks": response_chunks}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/embed", response_model=EmbedResponse)
async def embed_query(request: EmbedRequest):
    """
    Generates a vector for a single text string (e.g., a search query).
    """
    try:
        vector = model.embed(request.text)
        return {"vector": vector}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
