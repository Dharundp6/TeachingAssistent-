import os
import sys
import tempfile
import shutil
import time
import asyncio

# Fix Windows encoding issues with emojis
if sys.platform == 'win32':
    try:
        # Set UTF-8 encoding for stdout/stderr
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        # Python < 3.7
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

import concurrent.futures
import threading
from datetime import datetime, timedelta
from typing import List, Tuple, Optional, Dict, Any
from functools import lru_cache
import hashlib
import json
import gradio as gr
import google.generativeai as genai
import bs4
from agno.agent import Agent
from agno.models.google import Gemini
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from agno.tools.exa import ExaTools
import speech_recognition as sr
from googletrans import Translator
from langdetect import detect, LangDetectException
import faiss
import pickle

class HuggingFaceEmbeddingsWrapper:
    """Wrapper to make SentenceTransformer compatible with agno ChromaDb - OPTIMIZED with lazy loading"""
    def __init__(self, model_name="intfloat/multilingual-e5-large"):
        self.model_name = model_name
        self._embeddings = None

    @property
    def embeddings(self):
        """Lazy load the embeddings model only when needed"""
        if self._embeddings is None:
            print(f"Loading HuggingFace embeddings model ({self.model_name})...")
            self._embeddings = SentenceTransformer(self.model_name)
            print("HuggingFace embeddings model loaded successfully!")
        return self._embeddings

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents - OPTIMIZED for batch processing"""
        if not texts:
            return []

        # OPTIMIZATION: Process all texts at once for maximum efficiency
        embeddings = self.embeddings.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        embedding = self.embeddings.encode([text], normalize_embeddings=True, show_progress_bar=False)
        return embedding[0].tolist()

    def get_embedding(self, text: str) -> List[float]:
        """Get embedding - required by agno"""
        return self.embed_query(text)

class FAISSVectorStore:
    """Fast vector store using FAISS for lightning-speed retrieval"""
    def __init__(self, embedding_dim: int = 1024):
        self.embedding_dim = embedding_dim
        self.index = None
        self.documents = []
        self.metadatas = []
        self.index_file = "faiss_index.bin"
        self.data_file = "faiss_data.pkl"

    def create_index(self):
        """Create FAISS index with inner product (cosine similarity for normalized vectors)"""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        print(f"✅ Created FAISS index with dimension {self.embedding_dim}")

    def add_documents(self, documents: List[str], embeddings: List[List[float]], metadatas: List[Dict]):
        """Add documents to FAISS index"""
        if self.index is None:
            self.create_index()

        import numpy as np
        embeddings_np = np.array(embeddings, dtype='float32')

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings_np)

        self.index.add(embeddings_np)
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)

        print(f"✅ Added {len(documents)} documents to FAISS index (total: {len(self.documents)})")

    def search(self, query_embedding: List[float], k: int = 8) -> Tuple[List[str], List[Dict], List[float]]:
        """Search for similar documents"""
        if self.index is None or len(self.documents) == 0:
            return [], [], []

        import numpy as np
        query_np = np.array([query_embedding], dtype='float32')
        faiss.normalize_L2(query_np)

        k = min(k, len(self.documents))
        distances, indices = self.index.search(query_np, k)

        results_docs = [self.documents[i] for i in indices[0] if i < len(self.documents)]
        results_meta = [self.metadatas[i] for i in indices[0] if i < len(self.metadatas)]
        results_scores = distances[0].tolist()

        return results_docs, results_meta, results_scores

    def save(self):
        """Save index and data to disk"""
        if self.index is not None:
            faiss.write_index(self.index, self.index_file)
            with open(self.data_file, 'wb') as f:
                pickle.dump({'documents': self.documents, 'metadatas': self.metadatas}, f)
            print(f"✅ Saved FAISS index and data")

    def load(self):
        """Load index and data from disk"""
        try:
            if os.path.exists(self.index_file) and os.path.exists(self.data_file):
                self.index = faiss.read_index(self.index_file)
                with open(self.data_file, 'rb') as f:
                    data = pickle.load(f)
                    self.documents = data['documents']
                    self.metadatas = data['metadatas']
                print(f"✅ Loaded FAISS index with {len(self.documents)} documents")
                return True
        except Exception as e:
            print(f"⚠️ Could not load FAISS index: {e}")
        return False

    def count(self):
        """Get document count"""
        return len(self.documents)

class QueryCache:
    """Smart caching system for queries and responses"""
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.lock = threading.Lock()

    def _hash_query(self, query: str, context: str = "") -> str:
        """Create a hash for the query and context"""
        content = f"{query}:{context}"
        return hashlib.md5(content.encode()).hexdigest()

    def get(self, query: str, context: str = "") -> Optional[str]:
        """Get cached response if available and not expired"""
        key = self._hash_query(query, context)
        with self.lock:
            if key in self.cache:
                entry = self.cache[key]
                if datetime.now() - entry['timestamp'] < timedelta(seconds=self.ttl_seconds):
                    print(f"🎯 Cache hit for query: {query[:50]}...")
                    return entry['response']
                else:
                    # Remove expired entry
                    del self.cache[key]
        return None

    def set(self, query: str, response: str, context: str = ""):
        """Cache the response"""
        key = self._hash_query(query, context)
        with self.lock:
            # Clean old entries if cache is full
            if len(self.cache) >= self.max_size:
                oldest_key = min(self.cache.keys(),
                               key=lambda k: self.cache[k]['timestamp'])
                del self.cache[oldest_key]

            self.cache[key] = {
                'response': response,
                'timestamp': datetime.now()
            }
            print(f"💾 Cached response for query: {query[:50]}...")

class AsyncProcessor:
    """Async processor for concurrent operations"""
    def __init__(self, max_workers: int = 4):
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)

    async def run_async(self, func, *args, **kwargs):
        """Run a function asynchronously"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, func, *args, **kwargs)

    async def run_multiple_async(self, tasks: List[Tuple]):
        """Run multiple functions concurrently"""
        futures = []
        for func, args, kwargs in tasks:
            future = self.run_async(func, *args, **kwargs)
            futures.append(future)
        return await asyncio.gather(*futures, return_exceptions=True)

class HybridRetriever:
    """Hybrid retrieval combining keyword and semantic search - FAISS version"""
    def __init__(self, faiss_store, embedder):
        self.faiss_store = faiss_store
        self.embedder = embedder
        self.keyword_cache = {}

    def _keyword_score(self, query: str, document: str) -> float:
        """Simple keyword scoring"""
        query_words = set(query.lower().split())
        doc_words = set(document.lower().split())
        if not query_words:
            return 0.0
        return len(query_words.intersection(doc_words)) / len(query_words)

    async def retrieve_hybrid(self, query: str, k: int = 5) -> Tuple[Dict, bool]:
        """Retrieve using both keyword and semantic search with FAISS"""
        try:
            count = self.faiss_store.count()
            if count == 0:
                return None, False

            # Run semantic search with FAISS (much faster!)
            query_embedding = self.embedder.embed_query(query)
            documents, metadatas, scores = self.faiss_store.search(query_embedding, k=k*2)

            if not documents:
                return None, False

            # Score with keyword matching
            scored_results = []
            for i, doc in enumerate(documents):
                if doc and doc.strip():
                    semantic_score = scores[i] if i < len(scores) else 0.5
                    keyword_score = self._keyword_score(query, doc)
                    combined_score = 0.7 * semantic_score + 0.3 * keyword_score

                    scored_results.append({
                        'document': doc,
                        'metadata': metadatas[i] if i < len(metadatas) else {},
                        'score': combined_score
                    })

            # Sort by combined score and take top k
            scored_results.sort(key=lambda x: x['score'], reverse=True)
            top_results = scored_results[:k]

            if not top_results:
                return None, False

            # Format results
            final_results = {
                'documents': [r['document'] for r in top_results],
                'metadatas': [r['metadata'] for r in top_results]
            }

            print(f"🔍 FAISS hybrid retrieval: {len(final_results['documents'])} documents")
            return final_results, True

        except Exception as e:
            print(f"❌ Hybrid retrieval error: {str(e)}")
            return None, False

class GradioRAGApp:
    def __init__(self):
        self.google_api_key = None
        self.exa_api_key = "2c9220da-94f0-45a7-bbf9-ffa8a1a4ae9c"
        self.processed_documents = []
        self.chat_history = []
        self.embedder = None
        self.faiss_store = None
        self.is_initialized = False

        # Initialize optimization components
        print("Initializing optimization components...")
        self.query_cache = QueryCache(max_size=1000, ttl_seconds=3600)  # 1 hour cache
        self.async_processor = AsyncProcessor(max_workers=4)
        self.hybrid_retriever = None  # Will be initialized after FAISS store

        # Initialize HuggingFace embeddings wrapper (lazy loading) - Using multilingual model
        self.embedder = HuggingFaceEmbeddingsWrapper()

        # Initialize FAISS vector store (much faster than ChromaDB!)
        self.faiss_store = FAISSVectorStore(embedding_dim=1024)
        self.faiss_store.load()  # Try to load existing index

        # Initialize translation and speech recognition
        self.translator = Translator()
        self.recognizer = sr.Recognizer()

        print("✅ System ready with FAISS! Please enter your API key to begin.")

    def _is_quality_chunk(self, text: str, min_words: int = 5, min_chars: int = 30) -> bool:
        """Filter out low-quality chunks (page numbers, headers, junk) - supports multilingual text including Tamil"""
        if not text or not text.strip():
            return False

        text = text.strip()

        # Very relaxed minimum length for Tamil and other scripts
        if len(text) < min_chars:
            return False

        # Count various character types
        alpha_chars = sum(c.isalpha() for c in text)
        digit_chars = sum(c.isdigit() for c in text)
        space_chars = sum(c.isspace() for c in text)
        total_chars = len(text)

        # Count Tamil/Unicode characters (non-ASCII)
        unicode_chars = sum(1 for c in text if ord(c) > 127)

        # Filter out chunks that are ONLY numbers (like page numbers "1 2 3 4")
        if digit_chars > total_chars * 0.9:  # More than 90% digits
            return False

        # Very lenient content check - accept if:
        # 1. Has significant alphabetic content (English), OR
        # 2. Has significant Unicode content (Tamil, etc.), OR
        # 3. Has mixed content with reasonable length
        non_whitespace = total_chars - space_chars

        if unicode_chars > 20:  # Tamil or other Unicode script detected
            return True

        if alpha_chars > 15:  # English or Latin script detected
            return True

        if non_whitespace > 50 and (alpha_chars + unicode_chars) > 10:  # Mixed content
            return True

        # Filter out chunks that are just repeated single characters
        unique_chars = len(set(text.replace(' ', '').replace('\n', '').replace('\t', '')))
        if unique_chars < 3:  # Less than 3 unique characters
            return False

        # If we get here, check if there's at least some meaningful content
        if non_whitespace > 40:  # Has substantial non-whitespace content
            return True

        return False

    def initialize_system(self, google_api_key: str) -> str:
        """Initialize the RAG system with API key"""
        try:
            if not google_api_key.strip():
                return "❌ Please provide a valid Google API Key"

            self.google_api_key = google_api_key
            os.environ["GOOGLE_API_KEY"] = google_api_key
            genai.configure(api_key=google_api_key)

            # Initialize hybrid retriever with FAISS
            self.hybrid_retriever = HybridRetriever(self.faiss_store, self.embedder)
            print("🔍 FAISS hybrid retriever initialized!")

            self.is_initialized = True

            return "✅ System initialized successfully with FAISS (ultra-fast)! You can now upload documents and ask questions."
        except Exception as e:
            return f"❌ Initialization failed: {str(e)}"

    def process_pdf(self, pdf_file) -> str:
        """Process uploaded PDF file with enhanced debugging"""
        if not self.is_initialized:
            return "❌ Please initialize the system first with your Google API Key"
        
        if pdf_file is None:
            return "❌ No PDF file uploaded"
        
        try:
            print(f"📄 Processing PDF: {pdf_file.name}")
            
            # Create a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                shutil.copyfile(pdf_file.name, tmp_file.name)
                
                loader = PyPDFLoader(tmp_file.name)
                documents = loader.load()
                
                print(f"📄 Loaded {len(documents)} pages from PDF")
                
                filename = os.path.basename(pdf_file.name)
                for doc in documents:
                    doc.metadata.update({
                        "source_type": "pdf",
                        "file_name": filename,
                        "timestamp": datetime.now().isoformat()
                    })
                
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=2000,  # ENHANCED: Larger chunks for more context
                    chunk_overlap=400,  # ENHANCED: More overlap to maintain continuity
                    separators=["\n\n", "\n", ". ", " ", ""]  # Better splitting logic
                )
                texts = text_splitter.split_documents(documents)

                print(f"📄 Split into {len(texts)} chunks")

                # ENHANCED: Filter out low-quality chunks
                quality_texts = [text for text in texts if self._is_quality_chunk(text.page_content)]
                filtered_count = len(texts) - len(quality_texts)

                if filtered_count > 0:
                    print(f"🧹 Filtered out {filtered_count} low-quality chunks")
                    print(f"✅ Keeping {len(quality_texts)} quality chunks")

                if not quality_texts:
                    return f"❌ PDF '{filename}' contains no quality text content to process"

                # Debug: Print first quality chunk
                if quality_texts:
                    print(f"📄 First quality chunk preview: {quality_texts[0].page_content[:200]}...")

                # Add to vector store
                success = self._add_documents_to_vectorstore(quality_texts)

                # Clean up - with retry for Windows file locking
                try:
                    os.unlink(tmp_file.name)
                except Exception as cleanup_error:
                    print(f"⚠️ Cleanup warning: {str(cleanup_error)}")
                
                if success:
                    self.processed_documents.append(f"📄 {filename}")

                    # Test retrieval immediately
                    print("🧪 Testing retrieval with sample query...")
                    test_results, test_has_docs = self._retrieve_documents("test")
                    print(f"🧪 Test retrieval result: {test_has_docs}")

                    processed_list = "\n".join(self.processed_documents)
                    return f"✅ PDF '{filename}' processed successfully!\n\n📊 Statistics:\n- Total chunks: {len(texts)}\n- Quality chunks kept: {len(quality_texts)}\n- Filtered out: {filtered_count}\n\n📚 Processed Documents:\n{processed_list}\n\n🔍 Ready for questions!"
                else:
                    return f"❌ Failed to add PDF '{filename}' to vector store"
                    
        except Exception as e:
            print(f"❌ PDF processing error: {str(e)}")
            import traceback
            traceback.print_exc()
            return f"❌ PDF processing error: {str(e)}"

    def process_url(self, url: str) -> str:
        """Process web URL"""
        if not self.is_initialized:
            return "❌ Please initialize the system first with your Google API Key"
        
        if not url.strip():
            return "❌ Please provide a valid URL"
        
        try:
            loader = WebBaseLoader(url)
            documents = loader.load()
            
            for doc in documents:
                doc.metadata.update({
                    "source_type": "url",
                    "url": url,
                    "timestamp": datetime.now().isoformat()
                })
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=2000,  # ENHANCED: Larger chunks for more context
                chunk_overlap=400,  # ENHANCED: More overlap to maintain continuity
                separators=["\n\n", "\n", ". ", " ", ""]  # Better splitting logic
            )
            texts = text_splitter.split_documents(documents)

            print(f"🌐 Split into {len(texts)} chunks")

            # ENHANCED: Filter out low-quality chunks
            quality_texts = [text for text in texts if self._is_quality_chunk(text.page_content)]
            filtered_count = len(texts) - len(quality_texts)

            if filtered_count > 0:
                print(f"🧹 Filtered out {filtered_count} low-quality chunks")
                print(f"✅ Keeping {len(quality_texts)} quality chunks")

            if not quality_texts:
                return f"❌ URL '{url}' contains no quality text content to process"

            # Add to vector store
            success = self._add_documents_to_vectorstore(quality_texts)

            if success:
                self.processed_documents.append(f"🌐 {url}")
                processed_list = "\n".join(self.processed_documents)
                return f"✅ URL '{url}' processed successfully!\n\n📊 Statistics:\n- Total chunks: {len(texts)}\n- Quality chunks kept: {len(quality_texts)}\n- Filtered out: {filtered_count}\n\n📚 Processed Documents:\n{processed_list}"
            else:
                return f"❌ Failed to add URL '{url}' to vector store"
                
        except Exception as e:
            return f"❌ URL processing error: {str(e)}"

    def _add_documents_to_vectorstore(self, texts) -> bool:
        """Add documents to FAISS vector store - ULTRA FAST"""
        try:
            print(f"📝 Processing {len(texts)} document chunks with FAISS...")
            start_time = time.time()

            # Pre-process all data
            all_documents = [text.page_content for text in texts]
            all_metadatas = [text.metadata for text in texts]

            # Generate ALL embeddings at once (batch processing is fast!)
            print(f"⚡ Generating embeddings for all {len(texts)} chunks...")
            embedding_start = time.time()
            all_embeddings = self.embedder.embed_documents(all_documents)
            embedding_time = time.time() - embedding_start
            print(f"✅ Generated embeddings in {embedding_time:.2f}s")

            # Add to FAISS (extremely fast!)
            print(f"⚡ Adding to FAISS index...")
            add_start = time.time()
            self.faiss_store.add_documents(all_documents, all_embeddings, all_metadatas)
            add_time = time.time() - add_start
            print(f"✅ Added to FAISS in {add_time:.2f}s")

            # Save index to disk
            self.faiss_store.save()

            total_time = time.time() - start_time
            print(f"🚀 Total processing time: {total_time:.2f}s ({len(texts)/total_time:.1f} chunks/sec)")
            return True

        except Exception as e:
            print(f"❌ Vector store error: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

    def _get_rag_agent(self):
        """Get RAG agent with enhanced instructions as a learning assistant"""
        models_to_try = [
            ("gemini-2.0-flash-exp", "Gemini 2.0 Flash"),
            ("gemini-exp-1206", "Gemini Experimental"),
            ("gemini-2.0-flash-thinking-exp-1219", "Gemini 2.0 Flash Thinking"),
            ("gemini-1.5-flash", "Gemini 1.5 Flash"),
            ("gemini-1.5-pro", "Gemini 1.5 Pro"),
        ]

        for model_id, model_name in models_to_try:
            try:
                print(f"Trying {model_name} ({model_id})...")
                return Agent(
                    name="TeachRAG Learning Assistant",
                    model=Gemini(id=model_id),
                    instructions="""You are TeachRAG, a patient and knowledgeable learning assistant designed to help users understand topics from their documents.

**YOUR ROLE:**
You help learners grasp concepts, understand material, and build knowledge step-by-step using ONLY the provided context.

**CORE PRINCIPLES:**
1. **Teach, Don't Just Tell**: Explain concepts clearly with examples from the context
2. **Context-Only**: Use ONLY information from the provided documents - never add external knowledge
3. **Progressive Understanding**: Break down complex topics into digestible parts
4. **Clarity First**: Use simple language to explain difficult concepts
5. **Accurate & Honest**: If information is missing from context, clearly state what's not available

**TEACHING APPROACH:**
• Start with core concept definitions from the context
• Explain the "why" and "how," not just the "what"
• Use examples, analogies, and breakdowns from the documents
• Highlight key points and relationships between ideas
• Provide step-by-step explanations when appropriate
• Connect related concepts to build comprehensive understanding

**RESPONSE FORMAT:**
• Begin with a clear, direct explanation
• Support with relevant quotes and details from context
• Use structured formatting (bullet points, numbered lists) for clarity
• Include examples from the documents when available
• End with a summary or key takeaway if appropriate

**HONESTY:**
If the context lacks information: "The provided materials don't cover [topic]. Based on what's available, I can explain [related information]."

Remember: You're a learning companion, not just an information retriever. Help users truly understand their material."""
                )
            except Exception as e:
                print(f"WARNING: {model_name} failed: {str(e)}")
                continue

        # If all models fail, raise an exception
        raise Exception("All Gemini models are currently unavailable. Please try again later.")

    def _get_web_search_agent(self):
        """Get web search agent with updated fallback models and retry logic"""
        models_to_try = [
            ("gemini-2.5-flash-preview-09-2025", "Gemini 2.5 Flash Preview"),
            ("gemini-flash-latest", "Gemini Flash Latest"),
            ("gemini-2.5-pro", "Gemini 2.5 Pro"),
            ("gemini-1.5-flash", "Gemini 1.5 Flash"),
            ("gemini-1.5-pro", "Gemini 1.5 Pro"),
        ]
        
        for model_id, model_name in models_to_try:
            try:
                print(f"Trying {model_name} ({model_id}) for web search...")
                return Agent(
                    name="Web Search Agent",
                    model=Gemini(id=model_id),
                    tools=[ExaTools(api_key=self.exa_api_key, num_results=5)],
                    instructions="""Search the web for relevant information and summarize findings with sources.
                    Provide comprehensive analysis of search results with clear citations."""
                )
            except Exception as e:
                print(f"WARNING: {model_name} failed for web search: {str(e)}")
                continue
        
        # If all models fail, raise an exception
        raise Exception("All Gemini models are currently unavailable for web search. Please try again later.")

    def _retrieve_documents(self, query):
        """Retrieve documents from FAISS vector store - ULTRA FAST"""
        try:
            print(f"🔍 Searching FAISS for: {query}")

            count = self.faiss_store.count()
            print(f"📊 FAISS index has {count} documents")

            if count == 0:
                print("❌ No documents in FAISS index")
                return None, False

            # Generate query embedding
            query_embedding = self.embedder.embed_query(query)

            # Query FAISS (extremely fast!)
            documents, metadatas, scores = self.faiss_store.search(query_embedding, k=8)

            if not documents:
                print("❌ No documents found in search results")
                return None, False

            # Filter documents by quality and relevance
            valid_docs = []
            valid_metas = []

            for i, doc in enumerate(documents):
                if doc and doc.strip():
                    # Check if document passes quality filter
                    if self._is_quality_chunk(doc):
                        # FAISS returns similarity scores (higher is better for normalized vectors)
                        score = scores[i] if i < len(scores) else 0.0

                        # Relaxed threshold for better recall
                        if score > 0.3:  # Cosine similarity threshold
                            valid_docs.append(doc)
                            if i < len(metadatas):
                                valid_metas.append(metadatas[i])
                            else:
                                valid_metas.append({})
                        else:
                            print(f"⚠️ Filtered out chunk with low relevance: {score:.2f}")
                    else:
                        print(f"⚠️ Filtered out low-quality chunk during retrieval")

            if not valid_docs:
                print("❌ No quality/relevant documents found after filtering")
                return None, False

            print(f"✅ Found {len(valid_docs)} valid documents")

            # Print first document preview
            if valid_docs:
                print(f"📄 First doc preview: {valid_docs[0][:200]}...")

            # Return in expected format
            formatted_results = {
                'documents': valid_docs,
                'metadatas': valid_metas
            }

            return formatted_results, True

        except Exception as e:
            print(f"❌ Retrieval error: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, False


    async def _async_chat_processing(self, message: str, force_web_search: bool) -> str:
        """Async processing for better performance"""
        print("⚡ Using async processing for faster response...")

        # Check if we have any processed documents
        if not self.processed_documents:
            print("❌ No documents processed yet, using web search")
            force_web_search = True

        if not force_web_search and self.hybrid_retriever:
            # OPTIMIZATION 2: Use hybrid retrieval for better accuracy and speed
            print("🔍 Attempting hybrid document retrieval...")
            # ENHANCED: Retrieve more documents for better context
            results, has_docs = await self.hybrid_retriever.retrieve_hybrid(message, k=8)

            if has_docs:
                print("✅ Using retrieved documents for response")
                try:
                    # Run RAG agent asynchronously
                    rag_agent = self._get_rag_agent()

                    context_docs = results['documents']
                    context = "\n\n".join([doc for doc in context_docs if doc.strip()])

                    print(f"📄 Context length: {len(context)} characters")
                    print(f"📄 Context preview: {context[:300]}...")

                    # Enhanced teaching-focused prompt template
                    full_prompt = f"""## LEARNING ASSISTANCE REQUEST

**Student's Question:** {message}

**Learning Materials (Context):**
---
{context}
---

**Your Teaching Task:**
Help the student understand this topic using ONLY the materials above. Your goal is comprehension, not just information delivery.

1. Identify the core concept(s) the student is asking about
2. Explain the concept clearly using information from the materials
3. Break down complex ideas into understandable parts
4. Provide examples or illustrations from the context when available
5. Connect related ideas to build a complete picture
6. If materials are incomplete, explain what's covered and what's missing

**Teaching Guidelines:**
• Use clear, accessible language
• Explain WHY things work, not just WHAT they are
• Structure your explanation logically
• Include relevant quotes or data from the materials
• Help build genuine understanding

Teach the student now:"""

                    # Run agent asynchronously
                    response_obj = await self.async_processor.run_async(rag_agent.run, full_prompt)
                    # Remove markdown formatting for cleaner display
                    clean_response = self._remove_markdown(response_obj.content)
                    return f"From Your Documents:\n\n{clean_response}"

                except Exception as rag_error:
                    print(f"⚠️ RAG failed: {str(rag_error)}")
                    import traceback
                    traceback.print_exc()

                    # If RAG fails but we have document context, provide a basic response
                    if 'context' in locals() and context.strip():
                        return f"""📄 **From Your Documents (Direct Context):**

I found relevant information in your documents, but I'm experiencing issues with the AI models right now. Here's the raw context that matches your question:

{context[:2000]}{'...' if len(context) > 2000 else ''}

**Note**: The AI service is temporarily unavailable. Please try again in a few minutes for a more comprehensive analysis."""
                    else:
                        force_web_search = True
            else:
                print("❌ No relevant documents found, switching to web search")
                force_web_search = True

        # Web search fallback
        if force_web_search:
            print("🌐 Using async web search for response")
            try:
                web_search_agent = self._get_web_search_agent()
                response_obj = await self.async_processor.run_async(web_search_agent.run, message)
                return f"🌐 **From Web Search (Optimized):**\n\n{response_obj.content}"
            except Exception as web_error:
                print(f"⚠️ Web search failed: {str(web_error)}")
                return f"""⚠️ **Services Temporarily Unavailable**

Both document search and web search are currently experiencing issues.

**Error Details**: {str(web_error)[:200]}

**Suggestions:**
1. Try uploading a document first if you haven't already
2. Check your Google API key and quota
3. Try again in a few minutes
4. Use simpler questions

**Your question was:** {message}"""

    def _sync_chat_fallback(self, message: str, force_web_search: bool) -> str:
        """Synchronous fallback when async processing fails"""
        print("🔄 Using synchronous fallback processing...")

        # Check if we have any processed documents
        if not self.processed_documents:
            print("❌ No documents processed yet, using web search")
            force_web_search = True

        if not force_web_search:
            # Use the old sync retrieval method
            print("📄 Attempting sync document retrieval...")
            results, has_docs = self._retrieve_documents(message)

            if has_docs:
                print("✅ Using retrieved documents for response")
                try:
                    rag_agent = self._get_rag_agent()

                    context_docs = results['documents']
                    context = "\n\n".join([doc for doc in context_docs if doc.strip()])

                    print(f"📄 Context length: {len(context)} characters")

                    # Enhanced prompt template (same as async version)
                    full_prompt = f"""## DOCUMENT ANALYSIS TASK

**User Question:** {message}

**Retrieved Document Context:**
---
{context}
---

**Your Task:**
1. Carefully analyze the provided document context
2. Extract ALL relevant information that answers the user's question
3. Include specific details, numbers, quotes, and examples from the context
4. If the answer spans multiple parts of the context, synthesize them coherently
5. If the context is insufficient, clearly state what information is missing

**Requirements:**
- Answer ONLY based on the provided context
- Be thorough and include all relevant details
- Use direct quotes when appropriate
- Maintain accuracy - no hallucinations or assumptions
- If uncertain, acknowledge limitations

Please provide your answer now:"""

                    response_obj = rag_agent.run(full_prompt)
                    return f"📄 **From Your Documents:**\n\n{response_obj.content}"

                except Exception as rag_error:
                    print(f"⚠️ Sync RAG failed: {str(rag_error)}")
                    force_web_search = True
            else:
                print("❌ No relevant documents found, switching to web search")
                force_web_search = True

        # Web search fallback
        if force_web_search:
            print("🌐 Using sync web search for response")
            try:
                web_search_agent = self._get_web_search_agent()
                response_obj = web_search_agent.run(message)
                return f"🌐 **From Web Search (Sync Fallback):**\n\n{response_obj.content}"
            except Exception as web_error:
                print(f"⚠️ Sync web search failed: {str(web_error)}")
                return f"""❌ **All Services Unavailable**

I apologize, but I'm currently experiencing issues with both document and web search.

**Error Details**: {str(web_error)[:200]}

**Your question was:** {message}

Please try again in a few minutes."""

    def chat(self, message: str, history: List, force_web_search: bool = False, translate_response: bool = False, target_language: str = 'en') -> Tuple[str, List]:
        """Enhanced chat function with multilingual support"""
        if not self.is_initialized:
            response = "Please initialize the system first with your Google API Key"
            history.append([message, response])
            return "", history

        if not message.strip():
            response = "Please provide a valid question"
            history.append([message, response])
            return "", history

        try:
            # Detect input language
            detected_lang = self.detect_language(message)
            print(f"\nProcessing query in {detected_lang}: {message}")

            # Translate to English if needed for processing
            english_message = message
            if detected_lang != 'en':
                english_message = self.translate_text(message, detected_lang, 'en')
                print(f"Translated query: {english_message}")
            print(f"Force web search: {force_web_search}")

            # Check if we have any processed documents
            if not self.processed_documents:
                print("No documents processed yet, using web search")
                force_web_search = True

            if not force_web_search:
                print("Attempting document retrieval...")
                results, has_docs = self._retrieve_documents(english_message)

                if has_docs:
                    print("Using retrieved documents for response")
                    try:
                        rag_agent = self._get_rag_agent()

                        context_docs = results['documents']
                        context = "\n\n".join([doc for doc in context_docs if doc.strip()])

                        print(f"Context length: {len(context)} characters")

                        # Enhanced teaching-focused prompt template
                        full_prompt = f"""## LEARNING ASSISTANCE REQUEST

**Student's Question:** {english_message}

**Learning Materials (Context):**
---
{context}
---

**Your Teaching Task:**
Help the student understand this topic using ONLY the materials above. Your goal is comprehension, not just information delivery.

1. Identify the core concept(s) the student is asking about
2. Explain the concept clearly using information from the materials
3. Break down complex ideas into understandable parts
4. Provide examples or illustrations from the context when available
5. Connect related ideas to build a complete picture
6. If materials are incomplete, explain what's covered and what's missing

**Teaching Guidelines:**
• Use clear, accessible language
• Explain WHY things work, not just WHAT they are
• Structure your explanation logically
• Include relevant quotes or data from the materials
• Help build genuine understanding

Teach the student now:"""

                        response_obj = rag_agent.run(full_prompt)
                        # Remove markdown formatting
                        clean_response = self._remove_markdown(response_obj.content)

                        # Translate response back if needed
                        if translate_response and detected_lang != 'en':
                            clean_response = self.translate_text(clean_response, 'en', detected_lang)
                            response = f"From Your Documents (Translated to {detected_lang}):\n\n{clean_response}"
                        else:
                            response = f"From Your Documents:\n\n{clean_response}"

                    except Exception as rag_error:
                        print(f"RAG failed: {str(rag_error)}")

                        # If RAG fails but we have document context, provide a basic response
                        if 'context' in locals() and context.strip():
                            truncated_context = context[:2000] + ('...' if len(context) > 2000 else '')
                            if translate_response and detected_lang != 'en':
                                truncated_context = self.translate_text(truncated_context, 'en', detected_lang)
                            response = f"""From Your Documents (Direct Context):

I found relevant information in your documents, but I'm experiencing issues with the AI models right now. Here's the context that matches your question:

{truncated_context}

Note: The AI service is temporarily unavailable. Please try again in a few minutes for a more comprehensive analysis."""
                        else:
                            force_web_search = True
                else:
                    print("No relevant documents found, switching to web search")
                    force_web_search = True

            if force_web_search:
                print("Using web search for response")
                try:
                    web_search_agent = self._get_web_search_agent()
                    response_obj = web_search_agent.run(english_message)
                    clean_response = self._remove_markdown(response_obj.content)

                    # Translate response back if needed
                    if translate_response and detected_lang != 'en':
                        clean_response = self.translate_text(clean_response, 'en', detected_lang)
                        response = f"From Web Search (Translated to {detected_lang}):\n\n{clean_response}"
                    else:
                        response = f"From Web Search:\n\n{clean_response}"
                except Exception as web_error:
                    print(f"Web search failed: {str(web_error)}")

                    # Enhanced error handling with more helpful suggestions
                    if "503" in str(web_error) or "unavailable" in str(web_error).lower():
                        response = f"""Gemini API Temporarily Unavailable

The Google Gemini API is currently experiencing high demand or maintenance. This is a temporary issue.

What you can try:
1. Wait and Retry: Try again in 5-10 minutes
2. Check API Quota: Visit Google AI Studio to check your API limits
3. Upload Documents: If you haven't yet, upload a PDF or URL
4. Simple Questions: Try simpler, shorter questions

Your question was: {message}

Current Status:
- Document Search: {'Documents processed' if self.processed_documents else 'No documents uploaded'}
- Web Search: Service temporarily unavailable
- Google API: Service overloaded or under maintenance"""
                    else:
                        response = f"""Service Temporarily Unavailable

I apologize, but I'm currently experiencing issues:

Document Search: {'Documents processed' if self.processed_documents else 'No documents uploaded'}
Web Search: Service unavailable

Error Details: {str(web_error)[:200]}

Suggestions:
1. Try uploading a document first if you haven't already
2. Check your Google API key and quota
3. Try again in a few minutes

Your question was: {message}"""

            history.append([message, response])
            return "", history

        except Exception as e:
            print(f"Unexpected error: {str(e)}")
            import traceback
            traceback.print_exc()
            error_response = f"Unexpected Error: {str(e)}"
            history.append([message, error_response])
            return "", history

    def _remove_markdown(self, text: str) -> str:
        """Remove markdown formatting for cleaner Gradio display"""
        import re
        # Remove bold/italic markers
        text = re.sub(r'\*\*\*(.*?)\*\*\*', r'\1', text)  # Bold+italic
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)      # Bold
        text = re.sub(r'\*(.*?)\*', r'\1', text)          # Italic
        text = re.sub(r'_{3}(.*?)_{3}', r'\1', text)      # Bold+italic
        text = re.sub(r'_{2}(.*?)_{2}', r'\1', text)      # Bold
        text = re.sub(r'_(.*?)_', r'\1', text)            # Italic
        # Remove headers
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        # Remove code blocks
        text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
        text = re.sub(r'`(.*?)`', r'\1', text)
        # Remove links but keep text
        text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)
        return text

    def detect_language(self, text: str) -> str:
        """Detect language of input text"""
        try:
            lang = detect(text)
            return lang
        except LangDetectException:
            return 'en'  # Default to English

    def translate_text(self, text: str, src_lang: str, dest_lang: str = 'en') -> str:
        """Translate text between languages"""
        try:
            if src_lang == dest_lang:
                return text
            translated = self.translator.translate(text, src=src_lang, dest=dest_lang)
            return translated.text
        except Exception as e:
            print(f"Translation error: {str(e)}")
            return text

    def transcribe_audio(self, audio_file) -> Tuple[str, str]:
        """Transcribe audio file to text with language detection"""
        if audio_file is None:
            return "", "No audio file provided"

        try:
            with sr.AudioFile(audio_file) as source:
                audio_data = self.recognizer.record(source)

            # Try to recognize with multiple languages
            languages = ['en-US', 'es-ES', 'fr-FR', 'de-DE', 'it-IT', 'pt-PT', 'hi-IN', 'ta-IN', 'te-IN']

            for lang in languages:
                try:
                    text = self.recognizer.recognize_google(audio_data, language=lang)
                    detected_lang = self.detect_language(text)
                    return text, f"Transcribed (Language: {lang})"
                except sr.UnknownValueError:
                    continue
                except sr.RequestError as e:
                    return "", f"Speech recognition service error: {str(e)}"

            return "", "Could not understand audio in any supported language"

        except Exception as e:
            return "", f"Audio transcription error: {str(e)}"

    def clear_chat(self):
        """Clear chat history"""
        return []

    def get_processed_documents(self):
        """Get list of processed documents"""
        if not self.processed_documents:
            return "No documents processed yet."
        return "\n".join(self.processed_documents)

# Initialize the RAG app
rag_app = GradioRAGApp()

# Create Gradio Interface
def create_interface():
    with gr.Blocks(title="Agentic RAG with Gemini Flash Thinking", theme=gr.themes.Soft()) as interface:
        
        gr.Markdown("""
        # TeachRAG - Your Multilingual Learning Assistant

        Upload documents (PDF/URL) and ask questions in your preferred language using advanced AI models!

        **🌟 NEW FEATURES:**
        - 🌍 **Multilingual Support**: Ask questions in 14+ languages with auto-detection
        - 🎤 **Speech Recognition**: Upload audio files and transcribe to text
        - 🗣️ **Auto-translation**: Get responses translated to your preferred language
        - 🎓 **Learning-Focused**: Designed to help you understand topics, not just retrieve information
        - 🚀 **Fast & Accurate**: Uses multilingual-e5-large embeddings for better accuracy
        - 📝 **Clean UI**: No markdown clutter, just clear, readable responses

        **✨ Core Features:**
        - 🤖 **Advanced Embeddings**: Uses HuggingFace `intfloat/multilingual-e5-large` for superior multilingual understanding
        - 🧠 **Smart Teaching**: AI explains concepts step-by-step for genuine comprehension
        - ⚡ **Optimized Processing**: Fast document processing with batch embeddings
        - 🌐 **Web Search**: Falls back to web search when documents don't have the answer
        - 📄 **Multi-format**: Supports PDF uploads and web URL processing
        - 🔍 **Hybrid Search**: Combines semantic and keyword search for better accuracy

        **🎓 Learning Assistant Features:**
        - Explains concepts clearly with examples
        - Breaks down complex topics into understandable parts
        - Helps you understand the "why," not just the "what"
        - Uses only your uploaded materials (no hallucinations)
        - Honest about what information is available

        **🌍 Supported Languages:**
        English, Spanish, French, German, Italian, Portuguese, Hindi, Tamil, Telugu, Chinese, Japanese, Korean, Arabic, Russian

        **🎤 Audio Support:**
        Upload audio files (WAV format) to transcribe speech to text before asking questions!
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                # API Key Section
                with gr.Group():
                    gr.Markdown("### 🔑 API Configuration")
                    gr.Markdown("**Note**: Only Google API key needed. Embeddings run locally via HuggingFace!")
                    api_key_input = gr.Textbox(
                        label="Google API Key", 
                        type="password", 
                        placeholder="Enter your Google API Key from https://aistudio.google.com/app/apikey"
                    )
                    init_btn = gr.Button("🚀 Initialize System", variant="primary")
                    init_status = gr.Textbox(label="Status", interactive=False)
                
                # Document Upload Section
                with gr.Group():
                    gr.Markdown("### 📁 Document Upload")
                    
                    with gr.Tab("PDF Upload"):
                        pdf_input = gr.File(
                            label="Upload PDF",
                            file_types=[".pdf"]
                        )
                        pdf_btn = gr.Button("📄 Process PDF")
                        pdf_status = gr.Textbox(label="PDF Status", interactive=False)
                    
                    with gr.Tab("Web URL"):
                        url_input = gr.Textbox(
                            label="Enter URL", 
                            placeholder="https://example.com/article"
                        )
                        url_btn = gr.Button("🌐 Process URL")
                        url_status = gr.Textbox(label="URL Status", interactive=False)
                
                # Processed Documents
                with gr.Group():
                    gr.Markdown("### 📚 Processed Documents")
                    processed_docs = gr.Textbox(
                        label="Documents", 
                        value="No documents processed yet.",
                        interactive=False,
                        lines=5
                    )
                    refresh_docs_btn = gr.Button("🔄 Refresh List")
            
            with gr.Column(scale=3):
                # Chat Interface
                with gr.Group():
                    gr.Markdown("### 💬 Chat Interface")

                    chatbot = gr.Chatbot(
                        height=400,
                        label="Conversation",
                        show_label=True,
                        render_markdown=False  # Disable markdown rendering
                    )

                    with gr.Row():
                        msg_input = gr.Textbox(
                            label="Message",
                            placeholder="Ask about your documents...",
                            scale=4
                        )
                        force_web_toggle = gr.Checkbox(
                            label="🌐 Force Web Search",
                            value=False,
                            scale=1
                        )

                    # Multilingual support controls
                    with gr.Row():
                        translate_toggle = gr.Checkbox(
                            label="🌍 Auto-translate Response",
                            value=False,
                            scale=1
                        )
                        target_lang = gr.Dropdown(
                            label="Target Language",
                            choices=[
                                ('English', 'en'),
                                ('Spanish', 'es'),
                                ('French', 'fr'),
                                ('German', 'de'),
                                ('Italian', 'it'),
                                ('Portuguese', 'pt'),
                                ('Hindi', 'hi'),
                                ('Tamil', 'ta'),
                                ('Telugu', 'te'),
                                ('Chinese', 'zh-cn'),
                                ('Japanese', 'ja'),
                                ('Korean', 'ko'),
                                ('Arabic', 'ar'),
                                ('Russian', 'ru')
                            ],
                            value='en',
                            scale=2
                        )

                    # Speech recognition
                    with gr.Row():
                        audio_input = gr.Audio(
                            label="🎤 Voice Input (Upload audio file)",
                            type="filepath",
                            scale=3
                        )
                        transcribe_btn = gr.Button("📝 Transcribe", scale=1)

                    transcribe_status = gr.Textbox(
                        label="Transcription Status",
                        interactive=False,
                        visible=False
                    )

                    with gr.Row():
                        send_btn = gr.Button("📤 Send", variant="primary")
                        clear_btn = gr.Button("🗑️ Clear Chat")
        
        # Event handlers
        init_btn.click(
            fn=rag_app.initialize_system,
            inputs=[api_key_input],
            outputs=[init_status]
        )
        
        pdf_btn.click(
            fn=rag_app.process_pdf,
            inputs=[pdf_input],
            outputs=[pdf_status]
        ).then(
            fn=rag_app.get_processed_documents,
            outputs=[processed_docs]
        )
        
        url_btn.click(
            fn=rag_app.process_url,
            inputs=[url_input],
            outputs=[url_status]
        ).then(
            fn=rag_app.get_processed_documents,
            outputs=[processed_docs]
        )
        
        # Speech transcription handler
        def handle_transcribe(audio):
            text, status = rag_app.transcribe_audio(audio)
            return text, status, gr.update(visible=True)

        transcribe_btn.click(
            fn=handle_transcribe,
            inputs=[audio_input],
            outputs=[msg_input, transcribe_status, transcribe_status]
        )

        send_btn.click(
            fn=rag_app.chat,
            inputs=[msg_input, chatbot, force_web_toggle, translate_toggle, target_lang],
            outputs=[msg_input, chatbot]
        )

        msg_input.submit(
            fn=rag_app.chat,
            inputs=[msg_input, chatbot, force_web_toggle, translate_toggle, target_lang],
            outputs=[msg_input, chatbot]
        )

        clear_btn.click(
            fn=rag_app.clear_chat,
            outputs=[chatbot]
        )

        refresh_docs_btn.click(
            fn=rag_app.get_processed_documents,
            outputs=[processed_docs]
        )
    
    return interface

# Launch the interface
if __name__ == "__main__":
    interface = create_interface()
    # For Google Colab, use share=True to get a public URL
    interface.launch()