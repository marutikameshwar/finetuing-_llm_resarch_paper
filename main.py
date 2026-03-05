import fitz  # PyMuPDF
from typing import List, Dict, Any
from logger import get_logger

logger = get_logger(__name__)

def extract_text_from_pdf(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Extracts text from a PDF and returns a list of dictionaries containing
    page number and text content.
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages_content = []
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text("text")
            pages_content.append({"page": page_num + 1, "text": text})
        
        logger.info(f"Successfully extracted {len(pages_content)} pages from PDF.")
        return pages_content
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        raise e

def identify_sections(pages_content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Implements a heuristic logic gate to identify 'Methodology', 'Equations',
    and 'Algorithms' sections in the extracted text.
    Returns chunked text that passed the logic gates, with confidence scores.
    """
    relevant_chunks = []
    
    # Simple heuristics: keywords indicating relevant sections
    methodology_keywords = ["methodology", "method", "approach", "architecture", "implementation", "design", "experiment"]
    equation_keywords = ["equation", "formula", "derivation"]
    algorithm_keywords = ["algorithm", "pseudocode", "step", "procedure"]
    
    for page in pages_content:
        text = page["text"].lower()
        chunk_info = {"page": page["page"], "text": page["text"], "tags": []}
        confidence = 0.0
        
        # Check for methodology
        if any(kw in text for kw in methodology_keywords):
            chunk_info["tags"].append("Methodology")
            confidence += 0.4
            
        # Check for equations (basic heuristic)
        if any(kw in text for kw in equation_keywords) or text.count("=") > 3:
            chunk_info["tags"].append("Equations")
            confidence += 0.3
            
        # Check for algorithms
        if any(kw in text for kw in algorithm_keywords):
            chunk_info["tags"].append("Algorithms")
            confidence += 0.3
            
        if chunk_info["tags"]:
            chunk_info["confidence"] = round(min(confidence, 1.0), 2)
            relevant_chunks.append(chunk_info)

    logger.info(f"Identified {len(relevant_chunks)} relevant chunks out of {len(pages_content)} pages.")
    return relevant_chunks

def process_pdf(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """
    Main pipeline function for PDF processing: extraction -> section identification.
    """
    pages_content = extract_text_from_pdf(pdf_bytes)
    relevant_chunks = identify_sections(pages_content)
    return relevant_chunks
