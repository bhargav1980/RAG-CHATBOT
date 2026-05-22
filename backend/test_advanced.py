import os
import unittest
from unittest.mock import MagicMock, patch
from typing import List, Dict, Any

# Ensure we use test chroma DB dir so we don't mess up the actual database
os.environ["CHROMA_DB_DIR"] = "./data/test_chroma_db"

from backend import ingestion
from backend import vectorstore
from backend import generator
from backend import retriever
from backend import embeddings

class TestAdvancedRAG(unittest.TestCase):

    def setUp(self):
        # Clean up database collection
        vectorstore.clear_all()

    def tearDown(self):
        # Clean up database collection
        vectorstore.clear_all()

    def test_url_parsing(self):
        """Test parse_url logic by mocking HTTPX response."""
        mock_html = """
        <html>
            <head><title>Test Title</title></head>
            <body>
                <nav><a href="#home">Home</a></nav>
                <header><h1>Welcome to RAG</h1></header>
                <main>
                    <p>Artificial Intelligence is changing the world.</p>
                </main>
                <footer>&copy; 2026 Test</footer>
            </body>
        </html>
        """
        
        # Mock httpx Client context manager and get call
        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.text = mock_html
            mock_response.status_code = 200
            mock_client.get.return_value = mock_response
            mock_client_class.return_value.__enter__.return_value = mock_client
            
            result = ingestion.parse_url("https://example.com/test-article")
            
            # BeautifulSoup should strip nav, header, footer and keep main content text
            self.assertEqual(len(result), 1)
            self.assertIn("Artificial Intelligence is changing the world.", result[0]["text"])
            self.assertNotIn("Home", result[0]["text"])
            self.assertNotIn("Welcome to RAG", result[0]["text"])
            self.assertNotIn("2026 Test", result[0]["text"])

    def test_chromadb_filtering_and_retrieval(self):
        """Test file filtering in ChromaDB query_similar and retrieval."""
        # 1. Add document chunks from multiple files
        doc1_chunks = [
            {"text": "Apple is a tech company founded by Steve Jobs.", "filename": "apple.txt", "page_number": 1, "chunk_index": 0},
            {"text": "Apple manufactures iPhones and MacBooks.", "filename": "apple.txt", "page_number": 1, "chunk_index": 1}
        ]
        doc2_chunks = [
            {"text": "Microsoft is a tech company founded by Bill Gates.", "filename": "microsoft.txt", "page_number": 1, "chunk_index": 0}
        ]
        
        # Define mock embeddings (dimension must match what Chroma expects, e.g., 768 for gemini-embedding-001)
        dummy_embeddings_doc1 = [[0.1] * 768, [0.2] * 768]
        dummy_embeddings_doc2 = [[0.9] * 768]
        
        # Add to store
        vectorstore.add_documents(doc1_chunks, dummy_embeddings_doc1)
        vectorstore.add_documents(doc2_chunks, dummy_embeddings_doc2)
        
        # Verify document list count
        docs = vectorstore.list_documents()
        doc_names = {d["filename"] for d in docs}
        self.assertIn("apple.txt", doc_names)
        self.assertIn("microsoft.txt", doc_names)
        
        # Test full text reconstruction
        full_apple_text = vectorstore.get_document_text("apple.txt")
        self.assertEqual(
            full_apple_text,
            "Apple is a tech company founded by Steve Jobs.\n\nApple manufactures iPhones and MacBooks."
        )
        
        # 2. Query with filename filtering
        # Mock embed_text
        with patch('backend.embeddings.embed_text') as mock_embed:
            mock_embed.return_value = [0.15] * 768
            
            # Query without filter should return both files
            results_all = retriever.retrieve_relevant_chunks("tech company", top_k=5)
            self.assertTrue(len(results_all) > 0)
            
            # Query filtered to microsoft.txt only should ONLY return microsoft.txt chunks
            results_filtered = retriever.retrieve_relevant_chunks("tech company", top_k=5, filenames=["microsoft.txt"])
            self.assertEqual(len(results_filtered), 1)
            self.assertEqual(results_filtered[0]["metadata"]["filename"], "microsoft.txt")
            self.assertIn("Microsoft", results_filtered[0]["text"])

    def test_query_condenser(self):
        """Test prompt formulation for rephrasing query based on history using Ollama."""
        history = [
            {"role": "user", "content": "I want to visit France."},
            {"role": "assistant", "content": "France is beautiful! Paris is the capital."}
        ]
        follow_up = "What is its capital?"
        
        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.json.return_value = {"response": "What is the capital of France?"}
            mock_response.status_code = 200
            mock_client.post.return_value = mock_response
            mock_client_class.return_value.__enter__.return_value = mock_client
            
            condensed = generator.condense_query(None, follow_up, history)
            self.assertEqual(condensed, "What is the capital of France?")
            
            # Verify prompt construction contains history
            args, kwargs = mock_client.post.call_args
            self.assertIn("User: I want to visit France.", kwargs["json"]["prompt"])
            self.assertIn("Assistant: France is beautiful! Paris is the capital.", kwargs["json"]["prompt"])
            self.assertIn("Follow-up Question: What is its capital?", kwargs["json"]["prompt"])

if __name__ == "__main__":
    unittest.main()
