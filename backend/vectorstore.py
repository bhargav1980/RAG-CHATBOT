import os
import chromadb
from typing import List, Dict, Any
from dotenv import load_dotenv

# Load env variables
load_dotenv()

# Global Chroma client and collection placeholders
_chroma_client = None
_collection = None

def get_chroma_client() -> chromadb.PersistentClient:
    """
    Returns a lazily-initialized ChromaDB PersistentClient.
    """
    global _chroma_client
    if _chroma_client is None:
        db_dir = os.getenv("CHROMA_DB_DIR", "./data/chroma_db")
        # Ensure path is absolute for reliability
        db_dir = os.path.abspath(db_dir)
        os.makedirs(db_dir, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=db_dir)
    return _chroma_client

def get_collection() -> chromadb.Collection:
    """
    Retrieves or creates the default collection in ChromaDB.
    Configures it to use Cosine similarity space (hnsw:space: cosine).
    Automatically checks and handles dimension mismatch if models change.
    """
    global _collection
    if _collection is None:
        client = get_chroma_client()
        _collection = client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Verify collection dimensions against current embedding model
        try:
            # Get one document to check its embedding dimension
            existing = _collection.get(limit=1, include=["embeddings"])
            if existing is not None and existing.get("embeddings") is not None and len(existing["embeddings"]) > 0:
                existing_dim = len(existing["embeddings"][0])
                
                from backend import embeddings
                dummy_emb = embeddings.embed_text("dim_check")
                
                if dummy_emb and len(dummy_emb) != existing_dim:
                    print(f"ChromaDB dimension mismatch (Existing: {existing_dim}, New: {len(dummy_emb)}). Resetting collection 'documents'...")
                    try:
                        client.delete_collection("documents")
                    except Exception:
                        pass
                    _collection = client.get_or_create_collection(
                        name="documents",
                        metadata={"hnsw:space": "cosine"}
                    )
        except Exception as e:
            print(f"Warning during vector store dimension check: {e}")
            
    return _collection

def add_documents(chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
    """
    Adds document chunks and their corresponding embeddings to ChromaDB.
    """
    if not chunks:
        return
        
    collection = get_collection()
    
    ids = []
    documents = []
    metadatas = []
    
    for chunk in chunks:
        filename = chunk["filename"]
        chunk_idx = chunk["chunk_index"]
        page_num = chunk["page_number"]
        
        # Unique ID formulation: e.g., "document.pdf_chunk_0"
        chunk_id = f"{filename}_chunk_{chunk_idx}"
        ids.append(chunk_id)
        
        documents.append(chunk["text"])
        
        # ChromaDB requires metadata keys to be simple types (str, int, float, bool)
        metadatas.append({
            "filename": filename,
            "page_number": str(page_num),  # store as string in case of page ranges
            "chunk_index": int(chunk_idx)
        })
        
    collection.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=documents
    )

def query_similar(query_embedding: List[float], top_k: int = 5, filenames: List[str] = None) -> List[Dict[str, Any]]:
    """
    Queries the vector database for the top_k most similar chunks.
    Allows filtering to specific source documents (filenames).
    Converts ChromaDB distance to similarity score.
    """
    collection = get_collection()
    
    where_filter = None
    if filenames:
        if len(filenames) == 1:
            where_filter = {"filename": filenames[0]}
        elif len(filenames) > 1:
            where_filter = {"$or": [{"filename": name} for name in filenames]}
            
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )
    
    formatted_results = []
    
    # Check if results are empty
    if not results or not results["ids"] or len(results["ids"][0]) == 0:
        return formatted_results
        
    # Chroma returns a list of lists since we passed query_embeddings=[query_embedding]
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    
    for i in range(len(ids)):
        # Since space is cosine: similarity = 1 - cosine_distance
        distance = distances[i]
        similarity_score = 1.0 - distance
        
        formatted_results.append({
            "id": ids[i],
            "text": documents[i],
            "metadata": metadatas[i],
            "score": float(similarity_score)
        })
        
    return formatted_results

def delete_document(filename: str):
    """
    Deletes all chunks associated with a given filename from ChromaDB.
    """
    collection = get_collection()
    collection.delete(where={"filename": filename})

def list_documents() -> List[Dict[str, Any]]:
    """
    Lists all unique documents currently stored in ChromaDB,
    along with their chunk counts.
    """
    collection = get_collection()
    
    # Retrieve all metadatas
    data = collection.get(include=["metadatas"])
    
    if not data or not data["metadatas"]:
        return []
        
    doc_stats = {}
    for meta in data["metadatas"]:
        filename = meta["filename"]
        if filename not in doc_stats:
            doc_stats[filename] = 0
        doc_stats[filename] += 1
        
    # Return as list of dictionaries
    return [
        {"filename": name, "chunk_count": count}
        for name, count in doc_stats.items()
    ]

def clear_all():
    """
    Deletes the current collection and recreates it empty.
    """
    global _collection
    client = get_chroma_client()
    try:
        client.delete_collection("documents")
    except Exception:
        # If it doesn't exist, ignore
        pass
    _collection = None
    # Recreate
    get_collection()

def get_document_text(filename: str) -> str:
    """
    Retrieves all text chunks of a given document from ChromaDB and reconstructs
    the full text sorted by chunk index.
    """
    collection = get_collection()
    data = collection.get(
        where={"filename": filename},
        include=["documents", "metadatas"]
    )
    if not data or not data["documents"]:
        return ""
        
    # Reconstruct text in order of chunk index
    indexed_chunks = []
    for doc_text, meta in zip(data["documents"], data["metadatas"]):
        chunk_idx = meta.get("chunk_index", 0)
        indexed_chunks.append((chunk_idx, doc_text))
        
    # Sort by chunk_index
    indexed_chunks.sort(key=lambda x: x[0])
    return "\n\n".join(chunk[1] for chunk in indexed_chunks)

