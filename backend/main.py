import os
import shutil
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from backend import ingestion
from backend import embeddings
from backend import vectorstore
from backend import retriever
from backend import generator

app = FastAPI(
    title="RAG Document Chatbot API",
    description="A FastAPI backend for RAG document chunking, embedding, retrieval, and streaming generation using Google Gemini.",
    version="1.0.0"
)

# Enable CORS for frontend flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup temporary upload directory inside workspace
TEMP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "temp_uploads"))
os.makedirs(TEMP_DIR, exist_ok=True)

@app.on_event("startup")
async def startup_event():
    """
    Verifies connection to local Ollama server and logs status/warnings.
    """
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    llm_model = os.getenv("OLLAMA_LLM_MODEL", "llama3")
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    
    print("\n" + "="*50)
    print("=== AI Research Assistant Backend Startup ===")
    print(f"Ollama Host: {host}")
    print(f"LLM Model: {llm_model}")
    print(f"Embedding Model: {embed_model}")
    
    try:
        import httpx
        # Check connection
        response = httpx.get(f"{host}/api/tags", timeout=5.0)
        if response.status_code == 200:
            print("[OK] Connected to local Ollama server.")
            data = response.json()
            models = [m.get("name") for m in data.get("models", [])]
            
            # Check LLM
            llm_found = any(llm_model in m for m in models)
            if llm_found:
                print(f"[OK] LLM Model '{llm_model}' is available.")
            else:
                print(f"[WARNING] LLM Model '{llm_model}' not found in Ollama.")
                print(f"          Please run: ollama pull {llm_model}")
                
            # Check Embedding Model
            embed_found = any(embed_model in m for m in models)
            if embed_found:
                print(f"[OK] Embedding Model '{embed_model}' is available.")
            else:
                print(f"[WARNING] Embedding Model '{embed_model}' not found in Ollama.")
                print(f"          Please run: ollama pull {embed_model}")
        else:
            print(f"[WARNING] Ollama server returned status {response.status_code}.")
    except Exception as e:
        print("[ERROR] Could not connect to local Ollama server.")
        print(f"        Is Ollama running? Error details: {e}")
        print("        Download/run Ollama from: https://ollama.com")
    print("="*50 + "\n")

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    query: str
    history: List[Message] = []
    filenames: Optional[List[str]] = None
    web_search: bool = False

class URLRequest(BaseModel):
    url: str

@app.post("/upload", summary="Upload a document for ingestion")
async def upload_document(file: UploadFile = File(...)):
    """
    Ingests a document (PDF, TXT, DOCX), chunks it, generates embeddings,
    and stores it in ChromaDB.
    """
    # 1. Validate file extension
    filename = file.filename
    _, ext = os.path.splitext(filename.lower())
    if ext not in [".pdf", ".docx", ".txt", ".md"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Only PDF, DOCX, TXT, and MD are allowed."
        )

    temp_file_path = os.path.join(TEMP_DIR, filename)
    try:
        # 2. Save uploaded file to temp directory
        with open(temp_file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        # 3. Process and chunk the file
        chunks = ingestion.process_file(temp_file_path)
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail=f"The file '{filename}' contains no readable text."
            )
            
        # 4. Generate embeddings in batch (with size-10 chunking to prevent 429s)
        texts_to_embed = [chunk["text"] for chunk in chunks]
        embeddings_list = embeddings.embed_texts(texts_to_embed)
        
        # 5. Store in ChromaDB
        vectorstore.add_documents(chunks, embeddings_list)
        
        return {
            "filename": filename,
            "chunks_count": len(chunks),
            "status": "success",
            "message": f"Successfully ingested {len(chunks)} chunks from '{filename}'."
        }
        
    except Exception as e:
        # Log and raise HTTP Exception
        print(f"Error during ingestion of {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
        
    finally:
        # 6. Cleanup temporary file
        if os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
            except Exception as e:
                print(f"Warning: Failed to delete temp file {temp_file_path}: {e}")

@app.post("/upload-url", summary="Upload a website URL for ingestion")
async def upload_url(request: URLRequest):
    """
    Ingests a webpage URL, scrapes text, chunks it, generates embeddings,
    and stores it in ChromaDB.
    """
    url = request.url.strip()
    if not url.startswith(("http://", "https://")):
        raise HTTPException(
            status_code=400,
            detail="Invalid URL. Must start with http:// or https://"
        )
        
    try:
        # 1. Fetch and chunk webpage content
        chunks = ingestion.process_url(url)
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail=f"The URL '{url}' contains no readable text."
            )
            
        # 2. Generate embeddings in batches of 10
        texts_to_embed = [chunk["text"] for chunk in chunks]
        embeddings_list = embeddings.embed_texts(texts_to_embed)
        
        # 3. Store in ChromaDB
        vectorstore.add_documents(chunks, embeddings_list)
        
        return {
            "filename": url,
            "chunks_count": len(chunks),
            "status": "success",
            "message": f"Successfully ingested {len(chunks)} chunks from URL '{url}'."
        }
        
    except Exception as e:
        print(f"Error during ingestion of URL {url}: {e}")
        raise HTTPException(status_code=500, detail=f"URL ingestion failed: {str(e)}")

@app.post("/chat", summary="Query the chatbot (RAG)")
async def chat(request: ChatRequest):
    """
    Performs vector retrieval, formats RAG context, and streams the answer
    along with citations and token usage using Server-Sent Events (SSE).
    """
    query_str = request.query.strip()
    if not query_str:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
        
    try:
        # Convert Pydantic models to dicts
        history_dicts = [{"role": msg.role, "content": msg.content} for msg in request.history]
        
        # 1. Condense/rewrite query based on conversation history context
        condensed_query = generator.condense_query(None, query_str, history_dicts)
        
        # 2. Retrieve the top 5 relevant document chunks (with filename context filter)
        relevant_chunks = retriever.retrieve_relevant_chunks(
            condensed_query, 
            top_k=5, 
            filenames=request.filenames
        )
        
        # 3. Return SSE streaming response
        return StreamingResponse(
            generator.generate_answer_stream(
                query_str, 
                relevant_chunks, 
                history=history_dicts, 
                web_search=request.web_search
            ),
            media_type="text/event-stream"
        )
        
    except Exception as e:
        print(f"Error during chat query: {e}")
        raise HTTPException(status_code=500, detail=f"Chat generation failed: {str(e)}")


@app.get("/documents", summary="List all ingested documents")
async def list_documents():
    """
    Returns a list of all unique ingested document names and their chunk counts.
    """
    try:
        docs = vectorstore.list_documents()
        return docs
    except Exception as e:
        print(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {str(e)}")

@app.delete("/documents", summary="Clear all documents from database")
async def clear_documents():
    """
    Deletes all vectors and resets the ChromaDB vector store.
    """
    try:
        vectorstore.clear_all()
        return {"status": "success", "message": "All documents cleared from the vector database."}
    except Exception as e:
        print(f"Error clearing database: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear database: {str(e)}")

@app.delete("/documents/{filename:path}", summary="Delete a specific document")
async def delete_document(filename: str):
    """
    Deletes all chunks associated with a specific file.
    """
    if not filename:
        raise HTTPException(status_code=400, detail="Filename must be provided.")
        
    try:
        vectorstore.delete_document(filename)
        return {
            "filename": filename,
            "status": "success",
            "message": f"Successfully deleted '{filename}' from database."
        }
    except Exception as e:
        print(f"Error deleting document {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")

@app.get("/documents/{filename:path}/summary", summary="Generate a document summary")
async def get_document_summary(filename: str):
    """
    Retrieves the entire text of a document, sends it to gemini-2.5-flash with a summary prompt,
    and returns a structured Markdown summary.
    """
    if not filename:
        raise HTTPException(status_code=400, detail="Filename must be provided.")
        
    try:
        # Retrieve full text of the document
        full_text = vectorstore.get_document_text(filename)
        if not full_text:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{filename}' not found or has no content."
            )
            
        # Call Ollama API to generate a summary
        prompt = (
            f"Please generate a comprehensive, structured Markdown summary of the following document. "
            f"Use headings, bullet points, and highlight key concepts, takeaways, and findings. "
            f"Document Title/Source: {filename}\n\n"
            f"Document Content:\n{full_text}"
        )
        
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_LLM_MODEL", "llama3")
        import httpx
        
        try:
            with httpx.Client(timeout=180.0) as client:
                response = client.post(
                    f"{host}/api/generate",
                    json={
                        "model": model,
                        "prompt": prompt,
                        "stream": False
                    }
                )
                response.raise_for_status()
                summary_text = response.json().get("response", "").strip()
        except Exception as e:
            print(f"Error during Ollama summary generation: {e}")
            raise HTTPException(status_code=500, detail=f"Summary generation failed: {str(e)}")
            
        if not summary_text:
            summary_text = "Failed to generate summary content from Ollama."
            
        return {
            "filename": filename,
            "summary": summary_text
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error generating summary for {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Summary generation failed: {str(e)}")

