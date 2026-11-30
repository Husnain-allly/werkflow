"""Download TechQA-RAG-Eval into data/raw/techqa."""

from pathlib import Path

from werkflow.data.techqa import download

if __name__ == "__main__":
    download(Path(__file__).resolve().parents[1] / "data" / "raw" / "techqa")
