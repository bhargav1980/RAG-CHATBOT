import streamlit as st
import httpx
import json
import os
from typing import List, Dict, Any

# Set up page config
st.set_page_config(
    page_title="RAGBOT - Local RAG Chatbot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend API configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Custom CSS for rich premium aesthetics
st.markdown("""
<style>
    /* Import modern typography */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant Title Gradient */
    .title-gradient {
        background: linear-gradient(135deg, #a78bfa 0%, #6366f1 50%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3rem;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #64748b;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Glassmorphism sidebar elements */
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
    }
    
    /* Custom cards for uploaded documents */
    .doc-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 8px;
        padding: 10px 15px;
        margin-bottom: 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .doc-info {
        font-size: 0.9rem;
        color: #e2e8f0;
    }
    .doc-chunks {
        font-size: 0.75rem;
        color: #94a3b8;
    }
    
    /* Token metric box */
    .token-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 12px;
        padding: 15px;
        margin-top: 20px;
    }
    .token-title {
        color: #818cf8;
        font-size: 0.95rem;
        font-weight: 600;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 5px;
    }
    .token-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #ffffff;
    }
    
    /* Source citation badges */
    .citation-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 0.78rem;
        color: #a5b4fc;
        margin-right: 6px;
        margin-bottom: 6px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_tokens" not in st.session_state:
    st.session_state.session_tokens = {
        "prompt": 0,
        "completion": 0,
        "total": 0
    }
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "active_summary" not in st.session_state:
    st.session_state.active_summary = None

def fetch_uploaded_documents():
    """Fetches list of uploaded documents from the backend API."""
    try:
        response = httpx.get(f"{API_URL}/documents")
        if response.status_code == 200:
            st.session_state.uploaded_files = response.json()
        else:
            st.error(f"Error fetching documents: {response.text}")
    except httpx.ConnectError:
        st.session_state.uploaded_files = []

def upload_file_to_backend(uploaded_file):
    """Sends file to backend API for ingestion."""
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        response = httpx.post(f"{API_URL}/upload", files=files, timeout=60.0)
        if response.status_code == 200:
            st.toast(f"✅ Ingested: {uploaded_file.name}", icon="📁")
            return True
        else:
            res_json = response.json()
            st.error(f"Failed to upload '{uploaded_file.name}': {res_json.get('detail', response.text)}")
            return False
    except Exception as e:
        st.error(f"Network error during upload: {e}")
        return False

def delete_document_from_backend(filename: str):
    """Deletes document from backend API."""
    try:
        # Encode filename properly for URL path
        encoded_filename = httpx.utils.quote(filename)
        response = httpx.delete(f"{API_URL}/documents/{encoded_filename}")
        if response.status_code == 200:
            st.toast(f"🗑️ Deleted: {filename}", icon="🧹")
            fetch_uploaded_documents()
            st.rerun()
        else:
            st.error(f"Failed to delete '{filename}': {response.text}")
    except Exception as e:
        st.error(f"Network error during deletion: {e}")

def clear_all_documents():
    """Deletes all documents from database and resets session tokens."""
    try:
        response = httpx.delete(f"{API_URL}/documents")
        if response.status_code == 200:
            st.toast("🧹 Database reset successful!", icon="✨")
            st.session_state.messages = []
            st.session_state.session_tokens = {"prompt": 0, "completion": 0, "total": 0}
            fetch_uploaded_documents()
            st.rerun()
        else:
            st.error(f"Failed to clear database: {response.text}")
    except Exception as e:
        st.error(f"Network error: {e}")

# Fetch documents on startup
try:
    fetch_uploaded_documents()
    backend_online = True
except Exception:
    backend_online = False

# Sidebar design
with st.sidebar:
    st.markdown("<h2 style='color:#ffffff; margin-bottom:0;'>📁 Document Center</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#64748b; font-size:0.85rem;'>Upload documents to inject them into the vector database.</p>", unsafe_allow_html=True)
    
    if not backend_online:
        st.warning("⚠️ Backend FastAPI server is offline! Please start it using 'uvicorn backend.main:app' first.")
    
    # 1. File Uploader
    uploaded_files = st.file_uploader(
        "Upload files (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        key="uploader",
        disabled=not backend_online
    )
    
    # Handle uploads
    if uploaded_files:
        upload_triggered = False
        # Find which uploaded files are NOT already in the database
        db_filenames = {doc["filename"] for doc in st.session_state.uploaded_files}
        for u_file in uploaded_files:
            if u_file.name not in db_filenames:
                with st.spinner(f"Ingesting {u_file.name}..."):
                    success = upload_file_to_backend(u_file)
                    if success:
                        upload_triggered = True
                        
        if upload_triggered:
            fetch_uploaded_documents()
            st.rerun()

    # 1.5. Website Ingestion
    st.markdown("<h4 style='color:#e2e8f0; margin-top:20px; border-bottom: 1px solid #1e293b; padding-bottom: 5px;'>🌐 Web Ingestion</h4>", unsafe_allow_html=True)
    web_url_input = st.text_input("Ingest Webpage URL", placeholder="https://example.com/article", key="web_url_input", disabled=not backend_online)
    if st.button("🌐 Ingest URL", use_container_width=True, disabled=not backend_online or not web_url_input):
        with st.spinner(f"Ingesting URL: {web_url_input}..."):
            try:
                response = httpx.post(f"{API_URL}/upload-url", json={"url": web_url_input}, timeout=60.0)
                if response.status_code == 200:
                    st.toast(f"✅ Ingested website: {web_url_input}", icon="🌐")
                    fetch_uploaded_documents()
                    st.rerun()
                else:
                    res_json = response.json()
                    st.error(f"Failed to ingest URL: {res_json.get('detail', response.text)}")
            except Exception as e:
                st.error(f"Network error during URL ingestion: {e}")

    # 2. Document List
    st.markdown("<h4 style='color:#e2e8f0; margin-top:20px; border-bottom: 1px solid #1e293b; padding-bottom: 5px;'>Active Documents</h4>", unsafe_allow_html=True)
    
    if not st.session_state.uploaded_files:
        st.markdown("<p style='color:#64748b; font-size:0.85rem; font-style:italic;'>No documents uploaded yet.</p>", unsafe_allow_html=True)
    else:
        for doc in st.session_state.uploaded_files:
            filename = doc["filename"]
            chunks = doc["chunk_count"]
            
            # Custom layout for listing file and its actions
            cols = st.columns([3, 1, 1])
            with cols[0]:
                icon = "🌐" if filename.startswith(("http://", "https://")) else "📄"
                st.markdown(f"""
                <div class='doc-info'>
                    {icon} <b>{filename}</b>
                    <div class='doc-chunks'>{chunks} chunks</div>
                </div>
                """, unsafe_allow_html=True)
            with cols[1]:
                # Summarize button
                if st.button("📝", key=f"sum_{filename}", help=f"Summarize {filename}"):
                    with st.spinner(f"Summarizing {filename}..."):
                        try:
                            encoded_filename = httpx.utils.quote(filename)
                            response = httpx.get(f"{API_URL}/documents/{encoded_filename}/summary", timeout=120.0)
                            if response.status_code == 200:
                                st.session_state.active_summary = response.json()
                                st.rerun()
                            else:
                                st.error(f"Failed to summarize: {response.text}")
                        except Exception as e:
                            st.error(f"Error fetching summary: {e}")
            with cols[2]:
                # Unique key for delete button based on filename
                if st.button("🗑️", key=f"del_{filename}", help=f"Delete {filename}"):
                    delete_document_from_backend(filename)

    # 2.5. Focus Context & Search settings
    selected_files = []
    web_search_enabled = False
    if st.session_state.uploaded_files:
        st.markdown("<h4 style='color:#e2e8f0; margin-top:20px; border-bottom: 1px solid #1e293b; padding-bottom: 5px;'>🔍 Focus & Search</h4>", unsafe_allow_html=True)
        filenames = [doc["filename"] for doc in st.session_state.uploaded_files]
        selected_files = st.multiselect(
            "Focus Context (Selected sources only)",
            options=filenames,
            default=[],
            placeholder="Search all documents"
        )
        web_search_enabled = st.checkbox("🔍 Enable Web Search", value=False, help="Supplement document context with Google Search")

    # 3. Action Buttons
    if st.session_state.uploaded_files:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🧹 Clear All Documents", use_container_width=True, type="secondary"):
            clear_all_documents()

    # 4. Token Usage Metric Panel
    st.markdown("""
    <div class='token-box'>
        <div class='token-title'>⚡ Session Token Usage</div>
        <div style='display:flex; justify-content:space-between; margin-bottom: 8px;'>
            <span style='color:#94a3b8; font-size:0.85rem;'>Prompt:</span>
            <span style='color:#f8fafc; font-size:0.85rem; font-weight:600;'>{:,}</span>
        </div>
        <div style='display:flex; justify-content:space-between; margin-bottom: 8px;'>
            <span style='color:#94a3b8; font-size:0.85rem;'>Response:</span>
            <span style='color:#f8fafc; font-size:0.85rem; font-weight:600;'>{:,}</span>
        </div>
        <div style='border-top:1px solid rgba(255,255,255,0.1); margin-top:8px; padding-top:8px; display:flex; justify-content:space-between;'>
            <span style='color:#818cf8; font-size:0.9rem; font-weight:600;'>Total:</span>
            <span style='color:#ffffff; font-size:1.1rem; font-weight:700;'>{:,}</span>
        </div>
    </div>
    """.format(
        st.session_state.session_tokens["prompt"],
        st.session_state.session_tokens["completion"],
        st.session_state.session_tokens["total"]
    ), unsafe_allow_html=True)

# Main chat interface layout
st.markdown("<div class='title-gradient'>RAGBOT</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Ask questions and receive source-cited answers using Retrieval-Augmented Generation (RAG).</div>", unsafe_allow_html=True)

# Render Active Summary if selected
if st.session_state.get("active_summary"):
    summary_data = st.session_state.active_summary
    st.markdown(f"""
    <div style='background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(99, 102, 241, 0.3); border-radius: 12px; padding: 20px; margin-bottom: 20px;'>
        <div style='display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(255, 255, 255, 0.1); padding-bottom: 10px; margin-bottom: 15px;'>
            <h3 style='margin: 0; color: #a5b4fc;'>📝 Document Summary: {summary_data['filename']}</h3>
        </div>
        <div style='color: #e2e8f0; font-size: 0.95rem; line-height: 1.6;'>
    """, unsafe_allow_html=True)
    st.markdown(summary_data['summary'])
    st.markdown("</div>")
    if st.button("❌ Close Summary Panel", use_container_width=True):
        st.session_state.active_summary = None
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# Render Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # If it is an assistant message, render citations, queries, and usage
        if message["role"] == "assistant":
            # Search queries used
            if "search_queries" in message and message["search_queries"]:
                queries_html = " ".join([f"`{q}`" for q in message["search_queries"]])
                st.markdown(f"<div style='color: #94a3b8; font-size: 0.85rem; margin-top: 5px;'>🔍 <b>Google Search Queries:</b> {queries_html}</div>", unsafe_allow_html=True)
            
            # Local sources
            if "sources" in message and message["sources"]:
                st.markdown("<div style='margin-top:12px;'><b>Local Sources:</b></div>", unsafe_allow_html=True)
                badges_html = ""
                for src in message["sources"]:
                    filename = src.get("filename", "Unknown")
                    page = src.get("page_number", "N/A")
                    badges_html += f"<span class='citation-badge'>📚 {filename} (Pg. {page})</span>"
                st.markdown(badges_html, unsafe_allow_html=True)
                
            # Web sources
            if "web_sources" in message and message["web_sources"]:
                st.markdown("<div style='margin-top:12px;'><b>Web Grounding Sources:</b></div>", unsafe_allow_html=True)
                web_badges_html = ""
                for src in message["web_sources"]:
                    title = src.get("title", "Web Page")
                    uri = src.get("uri", "#")
                    web_badges_html += f"<a href='{uri}' target='_blank' class='citation-badge' style='text-decoration:none;'>🌐 {title}</a>"
                st.markdown(web_badges_html, unsafe_allow_html=True)
                
            if "usage" in message and message["usage"]:
                u = message["usage"]
                st.markdown(
                    f"<p style='color:#64748b; font-size:0.75rem; margin-top:8px;'>"
                    f"Tokens used this turn: {u.get('total_tokens', 0)} "
                    f"(Prompt: {u.get('prompt_tokens', 0)}, Completion: {u.get('completion_tokens', 0)})</p>",
                    unsafe_allow_html=True
                )

# User Chat Input
if prompt := st.chat_input("Ask a question about the uploaded documents...", disabled=not backend_online):
    # 1. Display User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
        
    # 2. Query Backend API and Stream Response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        citations_placeholder = st.empty()
        
        full_text = ""
        sources = []
        search_queries = []
        web_sources = []
        usage = {}
        
        # Call the stream endpoint
        try:
            history_payload = []
            for msg in st.session_state.messages[:-1]:
                history_payload.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
            
            payload = {
                "query": prompt,
                "history": history_payload,
                "filenames": selected_files if selected_files else None,
                "web_search": web_search_enabled
            }
            
            with httpx.stream(
                "POST", 
                f"{API_URL}/chat", 
                json=payload, 
                timeout=60.0
            ) as response:
                if response.status_code != 200:
                    response_placeholder.error(f"API Error ({response.status_code}): {response.read().decode()}")
                else:
                    for line in response.iter_lines():
                        if line.startswith("data: "):
                            data_str = line[len("data: "):]
                            event_data = json.loads(data_str)
                            
                            # Handle different event types
                            event_type = event_data.get("type")
                            content = event_data.get("content")
                            
                            if event_type == "text":
                                full_text += content
                                # Update response text dynamically
                                response_placeholder.markdown(full_text + "▌")
                            elif event_type == "sources":
                                sources = content
                            elif event_type == "search_queries":
                                if isinstance(content, list):
                                    for q in content:
                                        if q not in search_queries:
                                            search_queries.append(q)
                                q_str = " ".join([f"`{q}`" for q in search_queries])
                                response_placeholder.markdown(f"🔍 *Searching Google for:* {q_str}\n\n---\n\n{full_text}▌")
                            elif event_type == "web_sources":
                                for w_src in content:
                                    if w_src["uri"] not in [w["uri"] for w in web_sources]:
                                        web_sources.append(w_src)
                            elif event_type == "usage":
                                usage = content
                                # Add tokens to cumulative session counters
                                st.session_state.session_tokens["prompt"] += usage.get("prompt_tokens", 0)
                                st.session_state.session_tokens["completion"] += usage.get("completion_tokens", 0)
                                st.session_state.session_tokens["total"] += usage.get("total_tokens", 0)
                            elif event_type == "error":
                                response_placeholder.error(f"Generation error: {content}")
                                
                    # Remove trailing cursor
                    response_placeholder.markdown(full_text)
                    
                    # Construct and display final citations
                    citations_html = ""
                    if search_queries:
                        queries_html = " ".join([f"`{q}`" for q in search_queries])
                        citations_html += f"<div style='color: #94a3b8; font-size: 0.85rem; margin-top: 5px;'>🔍 <b>Google Search Queries:</b> {queries_html}</div>"
                        
                    if sources:
                        citations_html += "<div style='margin-top:12px;'><b>Local Sources:</b></div>"
                        for src in sources:
                            citations_html += f"<span class='citation-badge'>📚 {src['filename']} (Pg. {src['page_number']})</span>"
                            
                    if web_sources:
                        citations_html += "<div style='margin-top:12px;'><b>Web Grounding Sources:</b></div>"
                        for src in web_sources:
                            title = src.get("title", "Web Page")
                            uri = src.get("uri", "#")
                            citations_html += f"<a href='{uri}' target='_blank' class='citation-badge' style='text-decoration:none;'>🌐 {title}</a>"
                            
                    if usage:
                        citations_html += (
                            f"<p style='color:#64748b; font-size:0.75rem; margin-top:8px;'> "
                            f"Tokens used this turn: {usage.get('total_tokens', 0)} "
                            f"(Prompt: {usage.get('prompt_tokens', 0)}, Completion: {usage.get('completion_tokens', 0)})</p>"
                        )
                        
                    if citations_html:
                        citations_placeholder.markdown(citations_html, unsafe_allow_html=True)
                        
                    # Save answer details in chat history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": full_text,
                        "sources": sources,
                        "search_queries": search_queries,
                        "web_sources": web_sources,
                        "usage": usage
                    })
                    
                    # Trigger rerun to update sidebar session tokens metrics accurately
                    st.rerun()
                    
        except httpx.ConnectError:
            response_placeholder.error("⚠️ Connection error: Could not reach the backend API server. Is it running?")
        except Exception as e:
            response_placeholder.error(f"⚠️ Unexpected error: {str(e)}")

# Clear Chat button in main screen footer
if st.session_state.messages:
    st.markdown("<br><br>", unsafe_allow_html=True)
    cols = st.columns([6, 1])
    with cols[1]:
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
