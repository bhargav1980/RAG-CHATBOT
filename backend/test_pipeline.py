import os
import shutil
import tempfile
from dotenv import load_dotenv

# Load env variables before importing modules
load_dotenv()

from backend import ingestion
from backend import embeddings
from backend import vectorstore
from backend import retriever

def test_pipeline():
    print("=== Starting RAG Chatbot Pipeline Test ===")
    
    # 1. Check Ollama configuration and connection
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    print(f"Checking connection to Ollama at {host}...")
    try:
        import httpx
        res = httpx.get(f"{host}/api/tags", timeout=5.0)
        res.raise_for_status()
        print(f"[OK] Ollama is running. Configured models: {[m.get('name') for m in res.json().get('models', [])]}")
    except Exception as e:
        print(f"[FAIL] Could not connect to Ollama server at {host}. Is Ollama running? Error: {e}")
        return False

    # Override ChromaDB persistent dir to a test directory
    os.environ["CHROMA_DB_DIR"] = "./data/test_chroma_db"
    
    # Reset any existing test collection
    print("Initializing test vector store...")
    vectorstore.clear_all()
    
    # 2. Test Ingestion & Parsers
    print("\n--- 1. Testing Document Ingestion ---")
    temp_dir = tempfile.mkdtemp()
    test_txt_path = os.path.join(temp_dir, "gemini_facts.txt")
    
    test_content = (
        "Google Gemini is a family of highly capable multimodal AI models developed by Google. "
        "It includes models such as Gemini 1.5 Flash, Gemini 1.5 Pro, and Gemini 2.5 Flash. "
        "These models are trained to understand and generate text, code, images, audio, and video. "
        "The models can accept prompts with very large context windows, up to 2 million tokens for some versions."
    )
    
    with open(test_txt_path, "w", encoding="utf-8") as f:
        f.write(test_content)
        
    print(f"Created temporary test file at: {test_txt_path}")
    
    # Parse file
    try:
        chunks = ingestion.process_file(test_txt_path)
        print(f"[OK] Document successfully parsed. Total chunks created: {len(chunks)}")
        for i, chunk in enumerate(chunks):
            print(f"   Chunk {i}: Tokens={chunk['token_count']}, Page={chunk['page_number']}, File={chunk['filename']}")
            print(f"   Preview: {chunk['text'][:100]}...")
            
        assert len(chunks) > 0, "No chunks created"
        assert chunks[0]["filename"] == "gemini_facts.txt", "Filename mismatch in metadata"
    except Exception as e:
        print(f"[FAIL] Ingestion process failed: {e}")
        shutil.rmtree(temp_dir)
        return False

    # 3. Test Embeddings
    print("\n--- 2. Testing Embedding Generation ---")
    try:
        sample_text = chunks[0]["text"]
        emb = embeddings.embed_text(sample_text)
        print(f"[OK] Single text embedding generated. Vector dimensions: {len(emb)}")
        assert len(emb) == 768, f"Expected 768 dimensions for nomic-embed-text, got {len(emb)}"
        
        batch_embs = embeddings.embed_texts([sample_text])
        print(f"[OK] Batch embeddings generated. Count: {len(batch_embs)}")
        assert len(batch_embs) == 1, "Batch size mismatch"
    except Exception as e:
        print(f"[FAIL] Embedding generation failed: {e}")
        shutil.rmtree(temp_dir)
        return False

    # 4. Test Vector Database Storage
    print("\n--- 3. Testing Vector Database (ChromaDB) ---")
    try:
        # Get embeddings for all chunks
        embs = embeddings.embed_texts([c["text"] for c in chunks])
        # Add to vector database
        vectorstore.add_documents(chunks, embs)
        print("[OK] Added chunks to test database.")
        
        # Verify document list
        docs_list = vectorstore.list_documents()
        print(f"Current documents in DB: {docs_list}")
        assert any(d["filename"] == "gemini_facts.txt" for d in docs_list), "Document not found in list"
    except Exception as e:
        print(f"[FAIL] Vector database operations failed: {e}")
        shutil.rmtree(temp_dir)
        return False

    # 5. Test Retrieval
    print("\n--- 4. Testing Semantic Retrieval ---")
    try:
        query = "Tell me about Gemini 2.5 Flash and context windows"
        results = retriever.retrieve_relevant_chunks(query, top_k=2)
        print(f"Query: '{query}'")
        print(f"Retrieved {len(results)} chunks:")
        for r in results:
            print(f"  - Score: {r['score']:.4f} | Source: {r['metadata']['filename']} (Pg. {r['metadata']['page_number']})")
            print(f"    Text: {r['text'][:120]}...")
            
        assert len(results) > 0, "No chunks retrieved"
        assert results[0]["score"] > 0.0, "Relevance score should be greater than 0"
        print("[OK] Retrieval test completed successfully.")
    except Exception as e:
        print(f"[FAIL] Retrieval failed: {e}")
        shutil.rmtree(temp_dir)
        return False

    # Cleanup temp resources
    shutil.rmtree(temp_dir)
    print("\n=== All Tests Passed Successfully! ===")
    return True

if __name__ == "__main__":
    test_pipeline()
