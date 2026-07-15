"""
summarization_api.py — FastAPI REST interface for the Financial News Summarizer.

Endpoints
---------
POST /summarize          Full summarisation of raw article text
POST /summarize_url      Fetch article from URL, then summarise
POST /evaluate           Compare a generated summary against a reference
GET  /health             Liveness probe
GET  /model_info         Metadata about the loaded embedding model
"""

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.summarizer_service import SummarizerService
from utils.text_utils import fetch_article_from_url

# ── FastAPI application ──────────────────────────────────────
app = FastAPI(
    title="Financial News Summarizer API",
    description=(
        "Extractive summarisation of financial news articles "
        "powered by SentenceTransformers and TextRank."
    ),
    version="1.0.0",
)

# ── Initialise the summariser (loaded once at startup) ───────
summarizer = SummarizerService(
    model_name="all-MiniLM-L6-v2",
    num_sentences=3,
)


# ── Request / Response schemas ───────────────────────────────

class SummarizeRequest(BaseModel):
    """Body for ``POST /summarize``."""
    article: str = Field(
        ...,
        min_length=50,
        description="Full text of the financial news article.",
        json_schema_extra={
            "example": (
                "The Federal Reserve announced a 25 basis point increase "
                "in interest rates on Wednesday, bringing the federal funds "
                "rate to a range of 5.25% to 5.50%."
            ),
        },
    )
    num_sentences: Optional[int] = Field(
        None,
        ge=1,
        le=20,
        description="Number of sentences to extract (default: 3).",
    )
    model_name: Optional[str] = Field(
        None,
        description="Override the embedding model (minilm | mpnet | finbert).",
    )


class URLRequest(BaseModel):
    """Body for ``POST /summarize_url``."""
    url: str = Field(
        ...,
        description="URL of the financial news article to fetch and summarise.",
    )
    num_sentences: Optional[int] = Field(None, ge=1, le=20)


class EvaluateRequest(BaseModel):
    """Body for ``POST /evaluate``."""
    reference: str = Field(..., min_length=10)
    generated: str = Field(..., min_length=10)


class SummaryResponse(BaseModel):
    summary: str
    top_sentences: list[dict]
    num_original: int
    num_summary: int
    compression_ratio: float
    original_word_count: int
    summary_word_count: int
    avg_similarity: float
    sentence_scores: dict
    graph_info: dict


# ── Endpoints ────────────────────────────────────────────────

@app.post("/summarize", response_model=SummaryResponse)
async def summarize_article(request: SummarizeRequest):
    """
    Summarise a financial news article provided as plain text.
    """
    try:
        svc = summarizer
        # If a different model was requested, spin up a new service
        if request.model_name and request.model_name != "all-MiniLM-L6-v2":
            svc = SummarizerService(model_name=request.model_name)

        result = svc.summarize(
            text=request.article,
            num_sentences=request.num_sentences,
        )
        return result

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/summarize_url", response_model=SummaryResponse)
async def summarize_url(request: URLRequest):
    """
    Fetch a news article by URL, then run the summarisation pipeline.
    """
    article_text = fetch_article_from_url(request.url)
    if not article_text:
        raise HTTPException(
            status_code=400,
            detail="Could not extract article text from the provided URL.",
        )

    try:
        result = summarizer.summarize(
            text=article_text,
            num_sentences=request.num_sentences,
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/evaluate")
async def evaluate_summary(request: EvaluateRequest):
    """
    Compute ROUGE scores between a reference and generated summary.
    """
    return summarizer.evaluate_summary(request.reference, request.generated)


@app.get("/health")
async def health_check():
    """Simple liveness probe."""
    return {"status": "healthy", "service": "Financial News Summarizer"}


@app.get("/model_info")
async def model_info():
    """Return metadata about the currently loaded embedding model."""
    return summarizer.embedding_service.get_embedding_info()
