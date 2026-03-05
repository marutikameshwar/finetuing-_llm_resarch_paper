import os
import time
import requests

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
except ImportError:
    os.system("pip install reportlab")
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

def create_dummy_pdf(filename="test_paper.pdf"):
    c = canvas.Canvas(filename, pagesize=letter)
    c.drawString(100, 750, "Abstract")
    c.drawString(100, 730, "This is a test document.")
    c.drawString(100, 700, "Methodology")
    c.drawString(100, 680, "We use a novel method to extract text. This methodology is very effective and leverages RAG techniques.")
    c.drawString(100, 650, "Equations")
    c.drawString(100, 630, "The core equation is E = mc^2, representing mass-energy equivalence.")
    c.drawString(100, 600, "Algorithms")
    c.drawString(100, 580, "Our algorithm to traverse the graph is O(V+E) using standard BFS step by step.")
    c.save()
    print(f"Created {filename}")

def test_pipeline():
    create_dummy_pdf("test_paper.pdf")
    
    # Wait for API to be up
    print("Waiting for API to be ready...")
    for _ in range(30):
        try:
            requests.get("http://localhost:8000/docs")
            break
        except requests.exceptions.ConnectionError:
            time.sleep(2)
    else:
        print("API did not start in time.")
        return

    print("API is up. Testing upload...")
    with open("test_paper.pdf", "rb") as f:
        files = {"file": ("test_paper.pdf", f, "application/pdf")}
        r = requests.post("http://localhost:8000/upload", files=files)
        
    print(f"Upload Response: {r.status_code}")
    print(r.json())
    
    if r.status_code != 200:
        print("Upload failed.")
        return
        
    resp_data = r.json()
    paper_id = resp_data.get("paper_id")
    
    print(f"Testing ask-expert for paper_id={paper_id}...")
    payload = {
        "paper_id": paper_id,
        "query": "What methodology was used?",
        "top_k": 3
    }
    r2 = requests.post("http://localhost:8000/ask-expert", json=payload)
    print(f"Ask Response: {r2.status_code}")
    print(r2.json())

if __name__ == "__main__":
    test_pipeline()
