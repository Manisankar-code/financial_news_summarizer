"""
main.py — Entry point for the Financial News Summarizer project.

Usage
-----
    # Start the FastAPI server (default)
    python main.py

    # Start the Streamlit dashboard
    python main.py --ui

    # Run a quick demo on a sample article
    python main.py --demo
"""

import argparse
import json
import os
import sys
import textwrap

import pandas as pd
import uvicorn


def start_api(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Launch the FastAPI server with Uvicorn."""
    print("🚀 Starting Financial News Summarizer API …")
    print(f"   → Docs: http://localhost:{port}/docs")
    uvicorn.run(
        "api.summarization_api:app",
        host=host,
        port=port,
        reload=True,
    )


def start_ui() -> None:
    """Launch the Streamlit dashboard."""
    import subprocess
    ui_path = os.path.join(os.path.dirname(__file__), "ui", "streamlit_app.py")
    print("🖥️  Starting Streamlit dashboard …")
    subprocess.run([sys.executable, "-m", "streamlit", "run", ui_path])


def run_demo() -> None:
    """Run the summarisation pipeline on the first sample article and
    print the results to the console."""
    from services.summarizer_service import SummarizerService
    from utils.text_utils import count_words

    # Load a sample article
    csv_path = os.path.join(os.path.dirname(__file__), "data", "sample_articles.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        article = df.iloc[0]["article"]
        title = df.iloc[0]["title"]
    else:
        article = (
            "The Federal Reserve announced a 25 basis point increase in "
            "interest rates on Wednesday, bringing the federal funds rate "
            "to a range of 5.25% to 5.50%. This marks the eleventh rate "
            "hike since March 2022 as the central bank continues its fight "
            "against inflation. Fed Chair Jerome Powell stated that the "
            "decision was made to ensure inflation returns to the 2% target."
        )
        title = "Demo Article"

    print("=" * 72)
    print(f"📰  DEMO — {title}")
    print("=" * 72)

    print("\n📄 Original Article:\n")
    print(textwrap.fill(article, width=72))
    print(f"\n   Words: {count_words(article)}")

    # Run pipeline
    print("\n⏳ Running summarisation pipeline …\n")
    summarizer = SummarizerService(
        model_name="all-MiniLM-L6-v2",
        num_sentences=3,
    )
    result = summarizer.summarize(article, num_sentences=3)

    print("─" * 72)
    print("✅  SUMMARY\n")
    print(textwrap.fill(result["summary"], width=72))

    print(f"\n📊 Metrics:")
    print(f"   • Original sentences : {result['num_original']}")
    print(f"   • Summary sentences  : {result['num_summary']}")
    print(f"   • Original words     : {result['original_word_count']}")
    print(f"   • Summary words      : {result['summary_word_count']}")
    print(f"   • Compression ratio  : {result['compression_ratio']:.1%}")
    print(f"   • Avg similarity     : {result['avg_similarity']:.4f}")

    print("\n⭐ Top-ranked sentences:")
    for item in result["top_sentences"]:
        print(f"   [{item['score']:.4f}]  #{item['index']+1}: {item['sentence'][:80]}…")

    print(f"\n🕸️  Graph: {result['graph_info']}")
    print("=" * 72)


# ── CLI ──────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Financial News Summarizer"
    )
    parser.add_argument(
        "--ui", action="store_true",
        help="Launch the Streamlit dashboard instead of the API.",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run a quick demo summarisation and print results.",
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="API host (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help="API port (default: 8000).",
    )

    args = parser.parse_args()

    if args.demo:
        run_demo()
    elif args.ui:
        start_ui()
    else:
        start_api(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
