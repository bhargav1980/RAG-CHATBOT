from typing import List, Dict, Any
from backend import embeddings
from backend import vectorstore

def retrieve_relevant_chunks(query: str, top_k: int = 5, filenames: List[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieves the most semantically relevant chunks for a user query.
    
    Steps:
    1. Embeds the user query.
    2. Queries ChromaDB for top_k results (optionally filtered by source files).
    3. Re-ranks/sorts the results explicitly by similarity score.
    
    Returns:
        List of chunks with 'text', 'metadata', and 'score'.
    """
    if not query.strip():
        return []
        
    # 1. Embed query
    query_emb = embeddings.embed_text(query)
    
    # 2. Vector search in ChromaDB with filter
    chunks = vectorstore.query_similar(query_emb, top_k=top_k, filenames=filenames)
    
    # 3. Re-rank/Sort by similarity score (descending)
    # Chroma DB query returns them sorted, but we explicitly sort here for safety
    ranked_chunks = sorted(chunks, key=lambda x: x["score"], reverse=True)
    
    return ranked_chunks
