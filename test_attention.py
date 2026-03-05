import os
import time
import requests

def test_attention_pipeline():
    filename = "attention.pdf"
    if not os.path.exists(filename):
        print("Downloading Attention Is All You Need paper...")
        r = requests.get("https://arxiv.org/pdf/1706.03762.pdf")
        with open(filename, "wb") as f:
            f.write(r.content)
        print("Downloaded.")
    
    # Wait for API to be up
    print("Waiting for API to be ready...")
    for _ in range(30):
        try:
            requests.get("http://localhost:8000/docs")
            break
        except requests.exceptions.ConnectionError:
            time.sleep(2)
    else:
        print("API did not start in time. Make sure uvicorn app:app is running.")
        return

    print("API is up. Uploading Attention Is All You Need...")
    with open(filename, "rb") as f:
        files = {"file": (filename, f, "application/pdf")}
        r = requests.post("http://localhost:8000/upload", files=files)
        
    print(f"Upload Response: {r.status_code}")
    print(r.json())
    
    if r.status_code != 200:
        print("Upload failed.")
        return
        
    resp_data = r.json()
    paper_id = resp_data.get("paper_id")
    
    queries = [
        "how many encoders are there"
    ]
    
    for q in queries:
        print(f"\n=======================")
        print(f"Querying: {q}")
        payload = {
            "paper_id": paper_id,
            "query": q,
            "top_k": 3
        }
        r2 = requests.post("http://localhost:8000/ask-expert", json=payload)
        print(f"Response Code: {r2.status_code}")
        if r2.status_code == 200:
            r2_json = r2.json()
            print(f"Found {len(r2_json.get('sources', []))} context chunks.")
            for idx, src in enumerate(r2_json.get("sources", [])):
                print(f"  Source {idx+1}: Page {src.get('page')} | Tags: {src.get('tags')} | Confidence: {src.get('confidence')}")
            print(f"Generated Answer: {r2_json.get('answer')}")
            print("Prompt preview:")
            print(r2_json.get('prompt_used', '')[:300] + "\n...[truncated]...")
        else:
            print("Failed to get an answer.", r2.text)

if __name__ == "__main__":
    test_attention_pipeline()
