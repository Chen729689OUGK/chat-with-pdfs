import sys, json
import chromadb
import time 
from google import genai
from google.genai import types
from pypdf import PdfReader

MODELS = ["gemini-3.8-flash", "gemini-3.7-flash"]  # essayés dans l'ordre

def load_pdf(path):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            return [tuple(p) for p in json.load(f)]
    reader = PdfReader(path)
    return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]

def split_text(pages, size=800, overlap=150):
    chunks = []
    for page, text in pages:
        start = 0
        while start < len(text):
            chunks.append({"text": text[start:start + size], "page": page})
            start += size - overlap
    return chunks

def answer(question, store, client, k=8):
    res = store.query(query_texts=[question], n_results=k)
    print("Pages retrouvées :", sorted({m["page"] for m in res["metadatas"][0]}))
    context = "\n\n".join(
        f"[p. {m['page']}] {d}"
        for d, m in zip(res["documents"][0], res["metadatas"][0])
    )
    config = types.GenerateContentConfig(
        system_instruction=(
            "Réponds en français, uniquement à partir du contexte fourni. "
            "Cite les pages sous la forme (p. X). "
            "Si la réponse n'est pas dans le contexte, dis-le clairement."
        ),
    )
    contents = f"Contexte :\n{context}\n\nQuestion : {question}"

    for attempt in range(3):
        for model in MODELS:
            try:
                response = client.models.generate_content(
                    model=model, contents=contents, config=config
                )
                return response.text
            except Exception as e:
                print(f"[{model}] indisponible ({str(e)[:60]}...)")
        wait = 5 * (attempt + 1)
        print(f"Nouvel essai dans {wait}s...")
        time.sleep(wait)
    return "Le service Gemini est saturé, réessaie dans quelques minutes."

if __name__ == "__main__":
    chunks = split_text(load_pdf(sys.argv[1]))
    if not chunks:
        sys.exit("Aucun texte extrait : lance d'abord l'OCR.")
    store = chromadb.Client().create_collection("docs")
    store.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        metadatas=[{"page": c["page"]} for c in chunks],
    )
    client = genai.Client()  # lit GEMINI_API_KEY
    while True:
        q = input("\nQuestion (ou 'q') : ")
        if q.strip().lower() == "q":
            break
        print("\n" + answer(q, store, client))