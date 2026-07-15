"""Quick test to verify the full summarization pipeline works end-to-end."""
import sys
import os
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from services.summarizer_service import SummarizerService
import pandas as pd

def main():
    # Load sample article
    df = pd.read_csv("data/sample_articles.csv")
    article = df.iloc[0]["article"]
    title = df.iloc[0]["title"]

    print("TITLE:", title)
    print("ARTICLE LENGTH:", len(article.split()), "words")

    # Run pipeline
    print("\nLoading model and running pipeline...")
    summarizer = SummarizerService(model_name="all-MiniLM-L6-v2", num_sentences=3)
    result = summarizer.summarize(article, num_sentences=3)

    print("\n--- SUMMARY ---")
    print(result["summary"])
    print("\n--- METRICS ---")
    print("Original sentences:", result["num_original"])
    print("Summary sentences:", result["num_summary"])
    print("Compression ratio:", result["compression_ratio"])
    print("Original words:", result["original_word_count"])
    print("Summary words:", result["summary_word_count"])
    print("Avg similarity:", result["avg_similarity"])
    print("Graph info:", result["graph_info"])

    print("\n--- TOP SENTENCES ---")
    for item in result["top_sentences"]:
        score = item["score"]
        idx = item["index"] + 1
        sent = item["sentence"][:90]
        print("  [%.4f] #%d: %s..." % (score, idx, sent))

    # Test evaluation
    print("\n--- ROUGE EVALUATION ---")
    rouge = summarizer.evaluate_summary(article, result["summary"])
    for metric, scores in rouge.items():
        if metric != "error":
            print("  %s: P=%.4f R=%.4f F1=%.4f" % (metric, scores["precision"], scores["recall"], scores["f1"]))

    print("\nSUCCESS - Full pipeline verified!")

if __name__ == "__main__":
    main()
