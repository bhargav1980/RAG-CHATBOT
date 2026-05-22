import os
import fitz  # PyMuPDF
import docx
import tiktoken
import httpx
from bs4 import BeautifulSoup
from typing import List, Dict, Any, Tuple

# Use standard OpenAI cl100k_base encoder (used by GPT-4 and Gemini compatible tokenization)
TOKENIZER = tiktoken.get_encoding("cl100k_base")

def parse_pdf(file_path: str) -> List[Dict[str, Any]]:
    """
    Parses a PDF file and returns a list of pages with text content.
    Each page is represented as a dictionary with 'text' and 'page_number'.
    """
    pages = []
    try:
        # Open PDF document
        doc = fitz.open(file_path)
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()
            # Clean text (remove simple formatting issues)
            cleaned_text = " ".join(text.split())
            if cleaned_text.strip():
                pages.append({
                    "text": cleaned_text,
                    "page_number": page_num + 1  # 1-indexed for users
                })
        doc.close()
    except Exception as e:
        print(f"Error parsing PDF {file_path}: {e}")
        raise e
    return pages

def parse_docx(file_path: str) -> List[Dict[str, Any]]:
    """
    Parses a DOCX file and returns a list of text blocks.
    Since DOCX doesn't have native page numbers, we estimate pages
    by grouping paragraphs into blocks of approximately 300 words.
    """
    pages = []
    try:
        doc = docx.Document(file_path)
        current_page_text = []
        current_word_count = 0
        page_num = 1
        
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
                
            current_page_text.append(text)
            current_word_count += len(text.split())
            
            # Synthesize a new page every 300 words
            if current_word_count >= 300:
                pages.append({
                    "text": " ".join(current_page_text),
                    "page_number": page_num
                })
                current_page_text = []
                current_word_count = 0
                page_num += 1
                
        # Append any remaining text
        if current_page_text:
            pages.append({
                "text": " ".join(current_page_text),
                "page_number": page_num
            })
    except Exception as e:
        print(f"Error parsing DOCX {file_path}: {e}")
        raise e
    return pages

def parse_txt(file_path: str) -> List[Dict[str, Any]]:
    """
    Parses a TXT file and returns it as a single page (Page 1).
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        
        cleaned_text = " ".join(text.split())
        return [{
            "text": cleaned_text,
            "page_number": 1
        }]
    except Exception as e:
        print(f"Error parsing TXT {file_path}: {e}")
        raise e

def parse_url(url: str) -> List[Dict[str, Any]]:
    """
    Fetches the content of a URL, cleans the HTML, and returns the main text 
    as a single page (Page 1).
    """
    try:
        # Use a descriptive User-Agent as required by Wikipedia and standard web guidelines
        headers = {
            "User-Agent": "DocuMindResearchAssistant/1.0 (contact: research@documind.ai) Python-Httpx/0.25"
        }
        
        # Fetch URL content
        with httpx.Client(follow_redirects=True, headers=headers, timeout=15.0) as client:
            response = client.get(url)
            response.raise_for_status()
            
        html_content = response.text
        
        # Clean HTML
        soup = BeautifulSoup(html_content, "html.parser")
        
        # Remove script, style, navigation and footer elements
        for element in soup(["script", "style", "header", "footer", "nav", "aside"]):
            element.decompose()
            
        # Get text
        text = soup.get_text()
        
        # Clean whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        cleaned_text = " ".join(chunk for chunk in chunks if chunk)
        
        if not cleaned_text.strip():
            raise ValueError(f"No readable text content found at URL: {url}")
            
        return [{
            "text": cleaned_text,
            "page_number": 1
        }]
    except Exception as e:
        print(f"Error parsing URL {url}: {e}")
        raise e

def process_url(url: str) -> List[Dict[str, Any]]:
    """
    Fetches, cleans, parses, and chunks a URL.
    Returns list of chunks with metadata.
    """
    pages = parse_url(url)
    chunks = chunk_document(pages)
    
    # Inject URL as filename in metadata
    for chunk in chunks:
        chunk["filename"] = url
        
    return chunks

def chunk_document(pages: List[Dict[str, Any]], chunk_size: int = 512, overlap: int = 50) -> List[Dict[str, Any]]:
    """
    Chunks pages into token-based windows of size chunk_size with overlap.
    Tracks token offsets and page numbers accurately. If a chunk spans multiple pages,
    it records the start page and end page (e.g. 'Page 1-2').
    """
    chunks = []
    
    # 1. Convert all pages into token lists, tracking page mapping for each token
    token_page_map = []
    all_tokens = []
    
    for page in pages:
        text = page["text"]
        page_num = page["page_number"]
        tokens = TOKENIZER.encode(text)
        
        for t in tokens:
            all_tokens.append(t)
            token_page_map.append(page_num)
            
    if not all_tokens:
        return chunks
        
    # 2. Slice tokens with sliding window
    step = chunk_size - overlap
    if step <= 0:
        step = chunk_size // 2  # Safe default if overlap is too large
        
    chunk_index = 0
    i = 0
    total_tokens = len(all_tokens)
    
    while i < total_tokens:
        end_idx = min(i + chunk_size, total_tokens)
        chunk_tokens = all_tokens[i:end_idx]
        
        # Decode chunk text
        chunk_text = TOKENIZER.decode(chunk_tokens)
        
        # Determine page number(s) spanned by this chunk
        start_page = token_page_map[i]
        end_page = token_page_map[end_idx - 1]
        
        if start_page == end_page:
            page_citation = f"{start_page}"
        else:
            page_citation = f"{start_page}-{end_page}"
            
        chunks.append({
            "text": chunk_text,
            "page_number": page_citation,
            "chunk_index": chunk_index,
            "token_count": len(chunk_tokens)
        })
        
        chunk_index += 1
        # If we reached the end, stop
        if end_idx == total_tokens:
            break
        i += step
        
    return chunks

def process_file(file_path: str) -> List[Dict[str, Any]]:
    """
    Determines file type, parses it, and chunks it.
    Returns list of chunks with metadata.
    """
    _, ext = os.path.splitext(file_path.lower())
    
    if ext == ".pdf":
        pages = parse_pdf(file_path)
    elif ext == ".docx":
        pages = parse_docx(file_path)
    elif ext in [".txt", ".md"]:
        pages = parse_txt(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
        
    # Chunk the parsed document text
    filename = os.path.basename(file_path)
    chunks = chunk_document(pages)
    
    # Inject filename metadata into chunks
    for chunk in chunks:
        chunk["filename"] = filename
        
    return chunks
