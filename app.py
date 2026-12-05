import hashlib, io, json, time
import chromadb
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

MODELS = ["gemini-3.8-flash", "gemini-3.7-flash"]  # essayés dans l'ordre
EMBED_MODEL = "gemini-embedding-001"
DB_PATH = "./db"
SYSTEM = (
    "Réponds en français, uniquement à partir du contexte fourni. "
    "Cite les sources sous la forme (nom_du_fichier, p. X). "
    "Si la réponse n'est pas dans le contexte, dis-le clairement."
)

st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")
st.title("📄 Chat with your PDFs")


# ---------- Base vectorielle persistante ----------
@st.cache_resource
def get_db():
    return chromadb.PersistentClient(path=DB_PATH)


def collection_names(db):
    return [c.name if hasattr(c, "name") else c for c in db.list_collections()]


def file_id(f):
    return "g1_" + hashlib.sha1(f.getvalue()).hexdigest()[:16]


# ---------- Embeddings Gemini ----------
def embed(texts, task):
    client = genai.Client()  # lit GEMINI_API_KEY
    out = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        for attempt in range(5):
            try:
                res = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task),
                )
                out.extend(e.values for e in res.embeddings)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(10 * (attempt + 1))  # limite de débit : on patiente
    return out


# ---------- Extraction ----------
def ocr_page(pdf_bytes, page_index):
    """OCR via macOS Vision pour les pages sans texte (Mac uniquement)."""
    try:
        import pypdfium2 as pdfium
        import Vision
        from Foundation import NSData

        pdf = pdfium.PdfDocument(pdf_bytes)
        img = pdf[page_index].render(scale=2).to_pil().convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw = buf.getvalue()
        data = NSData.dataWithBytes_length_(raw, len(raw))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setRecognitionLanguages_(["fr-FR", "en-US"])
        handler.performRequests_error_([req], None)
        return "\n".join(r.topCandidates_(1)[0].string() for r in (req.results() or []))
    except Exception:
        return ""


def extract_pages(file, progress=None):
    if file.name.endswith(".json"):
        return [tuple(p) for p in json.loads(file.getvalue().decode("utf-8"))]
    raw = file.getvalue()
    reader = PdfReader(io.BytesIO(raw))
    pages = []
    for i, p in enumerate(reader.pages):
        text = p.extract_text() or ""
        if len(text.strip()) < 20:  # page probablement scannée
            text = ocr_page(raw, i) or text
        pages.append((i + 1, text))
        if progress:
            progress.progress((i + 1) / len(reader.pages), f"{file.name} : page {i + 1}/{len(reader.pages)}")
    return pages


def split_text(pages, size=800, overlap=150):
    chunks = []
    for page, text in pages:
        start = 0
        while start < len(text):
            piece = text[start:start + size].strip()
            if piece:
                chunks.append({"text": piece, "page": page})
            start += size - overlap
    return chunks


# ---------- Indexation (une seule fois par fichier) ----------
def ensure_indexed(f, bar):
    db = get_db()
    name = file_id(f)
    if name in collection_names(db):
        return name  # déjà sur le disque
    chunks = split_text(extract_pages(f, bar))
    if not chunks:
        return None
    bar.progress(1.0, f"{f.name} : calcul des embeddings...")
    vectors = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    col = db.create_collection(name, metadata={"filename": f.name})
    for i in range(0, len(chunks), 200):
        part = chunks[i:i + 200]
        col.add(
            ids=[f"{name}-{i + j}" for j in range(len(part))],
            documents=[c["text"] for c in part],
            metadatas=[{"page": c["page"], "source": f.name} for c in part],
            embeddings=vectors[i:i + 200],
        )
    return name


def retrieve(question, names, k):
    qv = embed([question], "RETRIEVAL_QUERY")[0]
    db = get_db()
    hits = []
    for n in names:
        col = db.get_collection(n)
        cnt = col.count()
        if cnt == 0:
            continue
        r = col.query(
            query_embeddings=[qv],
            n_results=min(k, cnt),
            include=["documents", "metadatas", "distances"],
        )
        hits += list(zip(r["distances"][0], r["documents"][0], r["metadatas"][0]))
    hits.sort(key=lambda h: h[0])  # plus petite distance = plus proche
    return [(d, m) for _, d, m in hits[:k]]


# ---------- Réponse ----------
def ask_llm(question, hits):
    context = "\n\n".join(f"[{m['source']}, p. {m['page']}] {d}" for d, m in hits)
    client = genai.Client()
    config = types.GenerateContentConfig(system_instruction=SYSTEM)
    contents = f"Contexte :\n{context}\n\nQuestion : {question}"
    for attempt in range(3):
        for model in MODELS:
            try:
                return client.models.generate_content(
                    model=model, contents=contents, config=config
                ).text
            except Exception:
                continue
        time.sleep(5 * (attempt + 1))
    return "⚠️ Le service Gemini est saturé, réessaie dans quelques minutes."


# ---------- Interface ----------
with st.sidebar:
    st.header("Documents")
    files = st.file_uploader(
        "Upload PDF(s)", type=["pdf", "json"], accept_multiple_files=True
    )
    k = st.slider("Passages récupérés (k)", 2, 12, 8)
    if st.button("Effacer la conversation"):
        st.session_state.messages = []
    if st.button("Vider l'index sauvegardé"):
        db = get_db()
        for n in collection_names(db):
            db.delete_collection(n)
        st.session_state.pop("signature", None)
        st.success("Index vidé (les fichiers uploadés seront ré-indexés).")

if not files:
    st.info("Upload un ou plusieurs PDF dans la barre latérale pour commencer.")
    st.stop()

signature = tuple((f.name, f.size) for f in files)
if st.session_state.get("signature") != signature:
    bar = st.progress(0.0, "Préparation...")
    try:
        names = [n for n in (ensure_indexed(f, bar) for f in files) if n]
    except Exception as e:
        bar.empty()
        st.error(f"Erreur pendant l'indexation : {e}")
        st.stop()
    bar.empty()
    st.session_state.update(signature=signature, names=names, messages=[])

names = st.session_state.names
if not names:
    st.error("Aucun texte extrait. Si le PDF est scanné, l'OCR macOS n'a rien trouvé.")
    st.stop()

total = sum(get_db().get_collection(n).count() for n in names)
st.sidebar.success(f"{len(names)} fichier(s), {total} passages indexés")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']} — p. {s['page']}**\n\n{s['text'][:400]}...")

if question := st.chat_input("Pose une question sur tes documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Je cherche dans tes documents..."):
            hits = retrieve(question, names, k)
            answer = ask_llm(question, hits)
        st.markdown(answer)
        sources = [{"source": m["source"], "page": m["page"], "text": d} for d, m in hits]
        with st.expander("Sources"):
            for s in sources:
                st.markdown(f"**{s['source']} — p. {s['page']}**\n\n{s['text'][:400]}...")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )