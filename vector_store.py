import os
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from logger import get_logger

logger = get_logger(__name__)

# Initialize embedding model (runs locally)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
logger.info(f"Loading embedding model: {MODEL_NAME}")
try:
    embedding_model = SentenceTransformer(MODEL_NAME)
except Exception as e:
    logger.error(f"Failed to load sentence-transformers model: {e}")
    raise e

# Initialize ChromaDB
DB_DIR = os.getenv("CHROMA_DB_DIR", "./data/chroma")
os.makedirs(DB_DIR, exist_ok=True)
chroma_client = chromadb.PersistentClient(path=DB_DIR)

COLLECTION_NAME = "research_papers"
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> List[str]:
    """Simple character-based chunking."""
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def index_paper_chunks(paper_id: str, relevant_chunks: List[Dict[str, Any]]) -> None:
    """
    Takes the chunks identified from main.py, embeds them, and stores in ChromaDB.
    """
    logger.info(f"Indexing {len(relevant_chunks)} chunks for paper {paper_id}")
    
    documents = []
    metadatas = []
    ids = []
    
    chunk_counter = 0
    for chunk_data in relevant_chunks:
        page = chunk_data["page"]
        text = chunk_data["text"]
        tags = chunk_data["tags"]
        confidence = float(chunk_data.get("confidence", 0.0))
        
        # Sub-chunk if the text is too large
        text_chunks = chunk_text(text)
        
        for i, sub_chunk in enumerate(text_chunks):
            documents.append(sub_chunk)
            metadatas.append({
                "paper_id": paper_id,
                "page": page,
                "tags": ",".join(tags),
                "confidence": confidence,
                "sub_chunk_index": i
            })
            ids.append(f"{paper_id}_p{page}_{chunk_counter}_{i}")
            
        chunk_counter += 1
            
    if documents:
        # Generate embeddings
        embeddings = embedding_model.encode(documents).tolist()
        
        # Add to ChromaDB
        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        logger.info(f"Successfully indexed {len(documents)} sub-chunks for {paper_id} into ChromaDB.")
    else:
        logger.warning(f"No documents to index for {paper_id}")

def retrieve_context(query: str, paper_id: str = None, top_k: int = 3) -> List[Dict[str, Any]]:
    """
    Retrieves the most relevant chunks for a given query.
    """
    query_embedding = embedding_model.encode([query]).tolist()
    
    where_clause = {"paper_id": paper_id} if paper_id else None
    
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_clause
    )
    
    context = []
    if results['documents'] and len(results['documents']) > 0:
        for i in range(len(results['documents'][0])):
            context.append({
                "text": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "distance": results['distances'][0][i] if 'distances' in results and results['distances'] else None
            })
            
    return context
