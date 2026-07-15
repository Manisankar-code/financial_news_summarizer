# Financial News Summarizer 📰

An end-to-end NLP project that automatically summarizes financial news articles using extractive summarization powered by **SentenceTransformers** and **TextRank**.

Simulates how Bloomberg summarizes thousands of financial articles for clients.

---

## 🏗️ Architecture

```
financial-news-summarizer/
│
├── data/
│   └── sample_articles.csv         # 5 sample financial news articles
│
├── models/
│   ├── __init__.py
│   └── embedding_model.py          # SentenceTransformer wrapper
│
├── services/
│   ├── __init__.py
│   ├── preprocessing.py            # NLTK-based text preprocessing
│   ├── embedding_service.py        # Embedding generation + caching
│   ├── similarity_service.py       # Cosine similarity matrix
│   ├── ranking_service.py          # TextRank via NetworkX
│   └── summarizer_service.py       # Full pipeline orchestrator
│
├── api/
│   ├── __init__.py
│   └── summarization_api.py        # FastAPI REST endpoints
│
├── ui/
│   ├── __init__.py
│   └── streamlit_app.py            # Interactive Streamlit dashboard
│
├── utils/
│   ├── __init__.py
│   └── text_utils.py               # URL scraping & text utilities
│
├── requirements.txt
├── main.py                          # CLI entry point
└── README.md
```

---

## 🚀 Quick Start

### 1. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### 3. Run the project

**Option A — Console demo:**
```bash
python main.py --demo
```

**Option B — FastAPI server:**
```bash
python main.py
# API docs → http://localhost:8000/docs
```

**Option C — Streamlit dashboard:**
```bash
python main.py --ui
# or directly:
streamlit run ui/streamlit_app.py
```

---

## 🔌 API Endpoints

| Method | Endpoint          | Description                          |
|--------|-------------------|--------------------------------------|
| POST   | `/summarize`      | Summarize raw article text           |
| POST   | `/summarize_url`  | Fetch & summarize from URL           |
| POST   | `/evaluate`       | Compute ROUGE scores                 |
| GET    | `/health`         | Health check                         |
| GET    | `/model_info`     | Loaded model metadata                |

### Example request

```bash
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "article": "The Federal Reserve announced a 25 basis point increase in interest rates on Wednesday, bringing the federal funds rate to a range of 5.25% to 5.50%. This marks the eleventh rate hike since March 2022 as the central bank continues its fight against inflation. Fed Chair Jerome Powell stated that the decision was made to ensure inflation returns to the 2% target. The move was widely anticipated by financial markets, with most economists predicting the increase. Higher interest rates typically slow economic growth by making borrowing more expensive for consumers and businesses.",
    "num_sentences": 2
  }'
```

### Example response

```json
{
  "summary": "The Federal Reserve announced a 25 basis point increase in interest rates on Wednesday, bringing the federal funds rate to a range of 5.25% to 5.50%. This marks the eleventh rate hike since March 2022 as the central bank continues its fight against inflation.",
  "top_sentences": [
    {"index": 0, "sentence": "...", "score": 0.2341},
    {"index": 1, "sentence": "...", "score": 0.2105}
  ],
  "num_original": 5,
  "num_summary": 2,
  "compression_ratio": 0.42,
  "original_word_count": 89,
  "summary_word_count": 37,
  "avg_similarity": 0.3125,
  "sentence_scores": {"0": 0.2341, "1": 0.2105, "2": 0.1890, "3": 0.1915, "4": 0.1749},
  "graph_info": {"nodes": 5, "edges": 8, "density": 0.8}
}
```

---

## 🧠 NLP Pipeline

```
Raw Article Text
       │
       ▼
┌──────────────┐
│ Preprocessing │  ← NLTK tokenization, stopword removal, cleaning
└──────┬───────┘
       │
       ▼
┌──────────────────┐
│ Sentence Embedding│ ← SentenceTransformers (MiniLM / MPNet / FinBERT)
└──────┬───────────┘
       │
       ▼
┌────────────────────┐
│ Similarity Matrix  │ ← Cosine similarity (scikit-learn)
└──────┬─────────────┘
       │
       ▼
┌─────────────────┐
│ TextRank Ranking│  ← PageRank on similarity graph (NetworkX)
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│ Sentence Selection│ ← Top-N sentences in document order
└──────┬────────────┘
       │
       ▼
  Final Summary
```

---

## 🎛️ Configuration

| Parameter             | Default              | Description                                |
|-----------------------|----------------------|--------------------------------------------|
| `model_name`          | `all-MiniLM-L6-v2`  | Embedding model                            |
| `num_sentences`       | 3                    | Sentences in the summary                   |
| `damping`             | 0.85                 | TextRank damping factor                    |
| `similarity_threshold`| 0.1                  | Min cosine sim for a graph edge            |

### Available Models

| Shortcut  | Full Name                    | Desc                       |
|-----------|------------------------------|----------------------------|
| `minilm`  | `all-MiniLM-L6-v2`          | Fast & lightweight         |
| `mpnet`   | `all-mpnet-base-v2`         | Higher accuracy            |
| `finbert` | `yiyanghkust/finbert-tone`   | Finance domain-specific    |

---

## 📈 Evaluation Metrics

- **ROUGE-1 / ROUGE-2 / ROUGE-L** — precision, recall, F1
- **Compression Ratio** — `summary_words / original_words`
- **Average Similarity** — mean off-diagonal cosine similarity

---

## 🛠️ Tech Stack

| Layer         | Technology                                        |
|---------------|---------------------------------------------------|
| Backend       | Python 3.10+, FastAPI, Uvicorn                    |
| NLP           | HuggingFace Transformers, SentenceTransformers    |
| Models        | MiniLM, MPNet, FinBERT                            |
| Summarization | TextRank (PageRank on similarity graph)           |
| Frontend      | Streamlit                                         |
| Libraries     | NLTK, scikit-learn, NetworkX, pandas, NumPy       |

---

## 📄 License

MIT
