import os
import time
from typing import List
import httpx
from dotenv import load_dotenv

# Load env variables
load_dotenv()

def get_ollama_config() -> tuple[str, str]:
    """
    Retrieves Ollama host and embedding model from environment.
    """
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    return ollama_host, embed_model

def embed_text(text: str) -> List[float]:
    """
    Generates embedding for a single text string using local Ollama.
    """
    if not text:
        return []
    
    host, model = get_ollama_config()
    max_retries = 3
    backoff_factor = 2
    
    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{host}/api/embed",
                    json={
                        "model": model,
                        "input": text
                    }
                )
                response.raise_for_status()
                data = response.json()
                if "embeddings" in data and isinstance(data["embeddings"], list) and len(data["embeddings"]) > 0:
                    return data["embeddings"][0]
                else:
                    raise ValueError(f"Unexpected response format from Ollama embed: {data}")
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"Failed to generate embedding for text after {max_retries} attempts: {e}")
                raise e
            sleep_time = backoff_factor ** attempt
            print(f"Ollama embed failed. Retrying in {sleep_time}s...")
            time.sleep(sleep_time)
            
    return []

def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generates embeddings for a list of text strings in batches using local Ollama.
    """
    if not texts:
        return []
    
    host, model = get_ollama_config()
    batch_size = 50
    all_embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        
        max_retries = 3
        backoff_factor = 2
        batch_embeddings = []
        
        for attempt in range(max_retries):
            try:
                with httpx.Client(timeout=60.0) as client:
                    response = client.post(
                        f"{host}/api/embed",
                        json={
                            "model": model,
                            "input": batch
                        }
                    )
                    response.raise_for_status()
                    data = response.json()
                    if "embeddings" in data and isinstance(data["embeddings"], list):
                        batch_embeddings = data["embeddings"]
                        break
                    else:
                        raise ValueError(f"Unexpected response format from Ollama batch embed: {data}")
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"Failed to generate batch embedding starting at index {i}: {e}")
                    raise e
                sleep_time = backoff_factor ** attempt
                print(f"Ollama batch embed failed. Retrying in {sleep_time}s...")
                time.sleep(sleep_time)
                
        if not batch_embeddings:
            raise ValueError(f"Failed to generate embeddings for batch starting at index {i}.")
            
        all_embeddings.extend(batch_embeddings)
        
        # Ollama is local, brief sleep just to yield
        time.sleep(0.1)
        
    return all_embeddings
