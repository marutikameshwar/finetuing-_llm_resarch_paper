import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn

from models import ProcessResponse, AskExpertRequest, AskExpertResponse, SourceChunk
from main import process_pdf
from vector_store import index_paper_chunks, retrieve_context
from distiller import DynamicPromptGenerator
from logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Autonomous Research-to-API Pipeline",
    description="Extracts logic from research papers and provides an expert persona API.",
    version="1.0.0"
)

prompt_generator = DynamicPromptGenerator()

@app.post("/upload", response_model=ProcessResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a research paper PDF.
    Extracts relevant methodology/equation sections and indexes them in ChromaDB.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    paper_id = str(uuid.uuid4())
    logger.info(f"Processing newly uploaded PDF: {file.filename} (Assigned ID: {paper_id})")
    
    try:
        content = await file.read()
        
        # 1. Extract and identify relevant sections
        relevant_chunks = process_pdf(content)
        
        if not relevant_chunks:
            logger.warning("No methodology, equations, or algorithms found in the document.")
            return ProcessResponse(
                paper_id=paper_id,
                message="PDF processed, but no relevant sections identified.",
                chunks_indexed=0
            )
            
        # 2. Index in Vector Store
        index_paper_chunks(paper_id, relevant_chunks)
        
        return ProcessResponse(
            paper_id=paper_id,
            message="Successfully processed and indexed paper.",
            chunks_indexed=len(relevant_chunks)
        )
        
    except Exception as e:
        logger.error(f"Error processing PDF: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

@app.post("/ask-expert", response_model=AskExpertResponse)
async def ask_expert(request: AskExpertRequest):
    """
    Query the researcher persona about a specific paper.
    Uses RAG to fetch context and build a dynamic system prompt.
    """
    logger.info(f"Received query for paper {request.paper_id}: {request.query}")
    
    # 1. Retrieve Context
    context_chunks = retrieve_context(request.query, request.paper_id, request.top_k)
    
    if not context_chunks:
        raise HTTPException(status_code=404, detail="No relevant context found for this query or paper_id.")
        
    # 2. Build Prompt
    prompt = prompt_generator.generate_prompt(context_chunks, request.query)
    
    # 3. Format Source Metadata
    sources = []
    for chunk in context_chunks:
        meta = chunk.get("metadata", {})
        sources.append(SourceChunk(
            text=chunk.get("text", ""),
            page=meta.get("page", 0),
            tags=meta.get("tags", ""),
            confidence=meta.get("confidence", 0.0)
        ))
        
    # 4. Mock LLM Response (In a real scenario, we'd pass `prompt` to an LLM like Mistral-7B)
    # Here we just echo the prompt setup for testing the pipeline
    mock_answer = f"Based on the {len(context_chunks)} contextual chunks found, I am the expert. (In a real deployment, the generated prompt would be passed to an LLM here to generate the actual response)."
    
    # Simple token estimation
    estimated_tokens = len(prompt.split()) + len(mock_answer.split())
    logger.info(f"Query answered. Estimated token usage: {estimated_tokens}")

    return AskExpertResponse(
        answer=mock_answer,
        sources=sources,
        prompt_used=prompt,
        estimated_tokens=estimated_tokens
    )

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
