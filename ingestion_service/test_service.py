import sys
import os

# Add current directory to sys.path
sys.path.append(os.getcwd())

from logic import chunk_text, EmbeddingModel
from main import app
from fastapi.testclient import TestClient

def test_logic():
    print("Testing Logic...")
    # Test chunking with overlap
    text = "0123456789" * 10  # 100 chars
    # Chunk size 10, overlap 2. Expected: "0123456789", "8901234567", ...
    chunks = chunk_text(text, chunk_size=10, overlap=2)
    assert len(chunks) > 1
    assert chunks[0] == "0123456789"
    # Second chunk should start with last 2 chars of first chunk ("89")
    assert chunks[1].startswith("89")
    print(f"Chunking passed. Generated {len(chunks)} chunks with overlap.")

    model = EmbeddingModel()
    vector = model.embed("Hello world")
    assert len(vector) == 384
    print("Embedding passed. Vector dim: 384")

def test_api():
    print("\nTesting API...")
    with TestClient(app) as client:
        # Test /embed
        response = client.post("/embed", json={"text": "Hello"})
        if response.status_code != 200:
            print(f"Error /embed: {response.status_code}")
            print(response.text)
        assert response.status_code == 200
        assert "vector" in response.json()
        assert len(response.json()["vector"]) == 384
        print("/embed endpoint passed.")

        # Test /process/text
        response = client.post("/process/text", json={"text": "Hello world. " * 10})
        if response.status_code != 200:
            print(f"Error /process/text: {response.status_code}")
            print(response.text)
        assert response.status_code == 200
        data = response.json()
        assert "chunks" in data
        assert len(data["chunks"]) > 0
        assert "vector" in data["chunks"][0]
        print("/process/text endpoint passed.")

import traceback

if __name__ == "__main__":
    try:
        test_logic()
        test_api()
        print("\nAll tests passed!")
    except Exception:
        print(f"\nTests FAILED:")
        traceback.print_exc()
        sys.exit(1)
