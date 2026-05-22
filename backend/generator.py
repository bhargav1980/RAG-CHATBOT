import json
import os
import urllib.parse
from typing import List, Dict, Any, Generator
import httpx
from bs4 import BeautifulSoup

def format_context(chunks: List[Dict[str, Any]]) -> str:
    """
    Formats the retrieved chunks into a clear text context block.
    """
    if not chunks:
        return "No document context available."
        
    formatted_blocks = []
    for chunk in chunks:
        meta = chunk["metadata"]
        filename = meta.get("filename", "Unknown File")
        page = meta.get("page_number", "N/A")
        text = chunk["text"]
        
        block = f"[Source File/URL: {filename}, Page: {page}]\n{text}"
        formatted_blocks.append(block)
        
    return "\n\n---\n\n".join(formatted_blocks)

def web_search_duckduckgo(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """
    Searches DuckDuckGo and extracts organic result titles, URLs, and snippets.
    100% free and requires no API keys.
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        
        with httpx.Client(headers=headers, timeout=12.0, follow_redirects=True) as client:
            response = client.get("https://html.duckduckgo.com/html/", params={"q": query})
            response.raise_for_status()
            
        soup = BeautifulSoup(response.text, "html.parser")
        results = []
        
        for div in soup.find_all("div", class_="result"):
            # Skip advertisement listings
            classes = div.get("class", [])
            if "result--ad" in classes or "result-ad" in classes:
                continue
                
            title_elem = div.find("a", class_="result__a")
            snippet_elem = div.find("a", class_="result__snippet")
            
            if title_elem:
                title = title_elem.get_text(strip=True)
                href = title_elem.get("href", "")
                
                # De-obfuscate the DuckDuckGo redirect link
                if "uddg=" in href:
                    actual_url = href.split("uddg=")[1].split("&")[0]
                    actual_url = urllib.parse.unquote(actual_url)
                else:
                    actual_url = href
                    
                snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""
                results.append({
                    "title": title,
                    "uri": actual_url,
                    "snippet": snippet
                })
                if len(results) >= max_results:
                    break
        return results
    except Exception as e:
        print(f"Web search scraping error: {e}")
        return []

def condense_query(client_dummy: Any, query: str, history: List[Dict[str, str]]) -> str:
    """
    Given conversation history and a follow-up query, rephrases the follow-up 
    query into a standalone search query using local Ollama.
    Note: client_dummy is accepted to keep compatibility with existing main.py calls.
    """
    if not history:
        return query
        
    history_str = ""
    for msg in history:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "")
        history_str += f"{role}: {content}\n"
        
    prompt = (
        "Given the following conversation history and a follow-up question, "
        "rephrase the follow-up question to be a standalone question (in English) "
        "that contains all necessary context from the conversation history. "
        "Do NOT add any explanations, introductory text, or markdown formatting. Just return the rephrased standalone question.\n\n"
        f"Chat History:\n{history_str}\n"
        f"Follow-up Question: {query}\n"
        "Standalone Question:"
    )
    
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_LLM_MODEL", "llama3")
    
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{host}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0
                    }
                }
            )
            response.raise_for_status()
            data = response.json()
            condensed = data.get("response", "").strip()
            return condensed if condensed else query
    except Exception as e:
        print(f"Error condensing query: {e}")
        return query

def generate_answer_stream(
    question: str, 
    retrieved_chunks: List[Dict[str, Any]], 
    history: List[Dict[str, str]] = None,
    web_search: bool = False
) -> Generator[str, None, None]:
    """
    Sends the formatted prompt to local Ollama and streams the response.
    Yields Server-Sent Event (SSE) data chunks containing text, sources, or token usage.
    """
    # 1. Handle Web Search Grounding if enabled
    web_context = ""
    web_sources = []
    
    if web_search:
        # Stream search query log to frontend first
        yield f"data: {json.dumps({'type': 'search_queries', 'content': [question]})}\n\n"
        
        # Scrape DuckDuckGo results
        search_results = web_search_duckduckgo(question)
        if search_results:
            web_sources = [{"title": r["title"], "uri": r["uri"]} for r in search_results]
            
            # Format search results into a clean context text
            search_blocks = []
            for idx, res in enumerate(search_results):
                search_blocks.append(f"[Web Reference {idx+1}: {res['title']} | URL: {res['uri']}]\n{res['snippet']}")
            web_context = "\n\n---\n\n".join(search_blocks)
            
        # Stream web sources to frontend immediately
        yield f"data: {json.dumps({'type': 'web_sources', 'content': web_sources})}\n\n"

    # 2. Format local document context
    local_context = format_context(retrieved_chunks)
    
    # Combine contexts
    combined_context = local_context
    if web_context:
        combined_context += "\n\n=== WEB SEARCH RESULTS ===\n\n" + web_context
        
    # 3. Construct System instructions based on search toggle
    if web_search:
        system_instruction = (
            "You are a helpful research assistant. Answer the user's question using the local document/website context "
            "and the web search results provided. Synthesize a comprehensive answer. "
            "For local documents, cite the source file and page numbers clearly. For web references, cite them appropriately. "
            "If the answer cannot be found in either, state that clearly."
        )
    else:
        system_instruction = (
            "You are a helpful assistant. Answer the user's question using ONLY the local context provided. "
            "Always cite the source document/website and page number. If the answer is not in the context, say: "
            "'I could not find this information in the uploaded documents.'"
        )
        
    # 4. Extract local source metadata and stream to frontend
    sources = []
    seen_sources = set()
    for chunk in retrieved_chunks:
        meta = chunk["metadata"]
        filename = meta.get("filename", "Unknown File")
        page = meta.get("page_number", "N/A")
        
        source_key = (filename, page)
        if source_key not in seen_sources:
            seen_sources.add(source_key)
            sources.append({
                "filename": filename,
                "page_number": page
            })
            
    yield f"data: {json.dumps({'type': 'sources', 'content': sources})}\n\n"
    
    # 5. Build prompt messages list for Ollama
    messages = [
        {"role": "system", "content": system_instruction}
    ]
    
    if history:
        for msg in history:
            role = msg.get("role", "user").lower()
            if role not in ["user", "assistant", "system"]:
                role = "user"
            messages.append({"role": role, "content": msg.get("content", "")})
            
    current_content = f"Context:\n{combined_context}\n\nQuestion: {question}"
    messages.append({"role": "user", "content": current_content})
    
    # 6. Request streaming from local Ollama chat API
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_LLM_MODEL", "llama3")
    
    try:
        # Use Client with a long timeout for streaming response
        with httpx.Client(timeout=120.0) as client:
            with client.stream(
                "POST",
                f"{host}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": True
                }
            ) as response:
                response.raise_for_status()
                
                prompt_eval_count = 0
                eval_count = 0
                
                for line in response.iter_lines():
                    if not line:
                        continue
                    
                    data = json.loads(line)
                    
                    # Yield text token
                    message_chunk = data.get("message", {})
                    text_chunk = message_chunk.get("content", "")
                    if text_chunk:
                        yield f"data: {json.dumps({'type': 'text', 'content': text_chunk})}\n\n"
                        
                    # Capture token usage stats on final chunk
                    if data.get("done", False):
                        prompt_eval_count = data.get("prompt_eval_count", 0)
                        eval_count = data.get("eval_count", 0)
                        
                # Yield token usage metadata
                if prompt_eval_count or eval_count:
                    usage = {
                        "prompt_tokens": prompt_eval_count,
                        "completion_tokens": eval_count,
                        "total_tokens": prompt_eval_count + eval_count
                    }
                    yield f"data: {json.dumps({'type': 'usage', 'content': usage})}\n\n"
                    
    except Exception as e:
        error_msg = f"Ollama generation error: {str(e)}"
        yield f"data: {json.dumps({'type': 'error', 'content': error_msg})}\n\n"
