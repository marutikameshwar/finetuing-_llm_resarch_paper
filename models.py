from pydantic import BaseModel
from typing import List, Optional

class ProcessResponse(BaseModel):
    paper_id: str
    message: str
    chunks_indexed: int

class AskExpertRequest(BaseModel):
    paper_id: str
    query: str
    top_k: int = 3

class SourceChunk(BaseModel):
    text: str
    page: int
    tags: str
    confidence: float

class AskExpertResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    prompt_used: str
    estimated_tokens: int 
