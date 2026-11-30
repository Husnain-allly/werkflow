"""Load the NVIDIA TechQA-RAG-Eval benchmark (Apache-2.0).

Dataset: https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval
- train.json : 910 questions (600 TRAIN_*, 310 DEV_*), 300 unanswerable
- corpus.zip : 28,481 IBM technical support notes (one .txt per document)

Split policy: tune on TRAIN, report final numbers on DEV.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

HF_BASE = "https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/resolve/main"
FILES = ("train.json", "corpus.zip")


@dataclass(frozen=True)
class Question:
    id: str
    split: str  # "TRAIN" or "DEV"
    question: str
    answer: str
    is_impossible: bool
    gold_doc_ids: tuple[str, ...]  # empty for unanswerable questions


@dataclass(frozen=True)
class Document:
    id: str  # filename without .txt, e.g. "swg21996508"
    text: str


def download(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = raw_dir / name
        if target.exists():
            print(f"[skip] {target} already exists")
            continue
        with requests.get(f"{HF_BASE}/{name}", stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            tmp = target.with_suffix(target.suffix + ".part")
            with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=name) as bar:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))
            tmp.rename(target)


def _doc_id(filename: str) -> str:
    return Path(filename).stem


def load_questions(raw_dir: Path) -> list[Question]:
    records = json.loads((raw_dir / "train.json").read_text(encoding="utf-8"))
    questions = []
    for r in records:
        impossible = r["is_impossible"] in (True, "True", "true")
        gold = tuple(_doc_id(c["filename"]) for c in (r.get("contexts") or []))
        questions.append(
            Question(
                id=r["id"],
                split=r["id"].split("_")[0],
                question=r["question"].strip(),
                answer=r["answer"],
                is_impossible=impossible,
                gold_doc_ids=gold,
            )
        )
    return questions


def load_corpus(raw_dir: Path) -> list[Document]:
    docs = []
    with zipfile.ZipFile(raw_dir / "corpus.zip") as zf:
        for name in zf.namelist():
            if not name.endswith(".txt"):
                continue
            text = zf.read(name).decode("utf-8", errors="replace")
            docs.append(Document(id=_doc_id(name), text=text))
    docs.sort(key=lambda d: d.id)
    return docs
