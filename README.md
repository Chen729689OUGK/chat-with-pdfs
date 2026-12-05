# 📄 Chat with your PDFs

Application RAG : upload un ou plusieurs PDF, pose des questions, et obtiens des
réponses basées uniquement sur tes documents, avec les pages sources.

## Fonctionnement

PDF → extraction du texte (OCR macOS pour les scans) → découpage en chunks →
embeddings Gemini → base vectorielle Chroma (persistante) → récupération des
passages pertinents → réponse de Gemini avec citations de pages.

## Stack

Python · Streamlit · ChromaDB · API Gemini (génération + embeddings) · pypdf

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="ta_clé"   # gratuite sur aistudio.google.com
streamlit run app.py
```

## Notes

- Les PDF scannés sont lus via l'OCR de macOS (Vision), donc fonctionnel sur Mac.
- L'index est sauvegardé dans `./db` : un document déjà traité n'est pas ré-indexé.

![Capture d'écran](docs/screenshot.png)