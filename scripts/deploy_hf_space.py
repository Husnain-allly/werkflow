"""Upload the API to a Hugging Face Space (Docker). Needs `hf auth login` first.

Usage: python scripts/deploy_hf_space.py --space <hf-username>/werkflow-api
Reads GROQ_API_KEY from the environment or .env and stores it as a Space *secret*
(never in the uploaded files). Optional: --model sets WERKFLOW_LLM_MODEL.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
RESULT_FILES = [
    "bm25_dev.json", "vector-bge-small-en_dev.json", "hybrid-bge-small-en_dev.json",
    "hybrid-bge-small-en+rerank-minilm-c30_dev.json", "vector-bge-small-techqa_dev.json",
    "hybrid-bge-small-techqa_dev.json", "answers_qwen3-4b-instruct_dev_prompt-v3.json", "gate_dev.json",
]


def read_env_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name:
                return v.strip().strip('"').strip("'")
    return None


def stage(dst: Path) -> None:
    shutil.copy(ROOT / "deploy/hf-space/Dockerfile", dst / "Dockerfile")
    shutil.copy(ROOT / "deploy/hf-space/README.md", dst / "README.md")
    shutil.copy(ROOT / "pyproject.toml", dst / "pyproject.toml")
    shutil.copytree(ROOT / "src", dst / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    shutil.copytree(ROOT / "artifacts", dst / "artifacts")
    (dst / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/download_techqa.py", dst / "scripts/download_techqa.py")
    (dst / "results").mkdir()
    for f in RESULT_FILES:
        shutil.copy(ROOT / "results" / f, dst / "results" / f)
    deploy = ROOT / "data/deploy"
    if not (deploy / "chunks.jsonl.gz").exists():
        raise SystemExit("data/deploy is missing: run python scripts/export_vectors.py first")
    shutil.copytree(deploy, dst / "data/deploy")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--space", required=True, help="e.g. your-hf-username/werkflow-api")
    p.add_argument("--model", default=None, help="Groq model id (WERKFLOW_LLM_MODEL)")
    args = p.parse_args()

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    key = read_env_key("GROQ_API_KEY")
    if key:
        api.add_space_secret(args.space, "GROQ_API_KEY", key)
        print("GROQ_API_KEY stored as a Space secret")
    else:
        print("warning: no GROQ_API_KEY found; add it in the Space settings as a secret")
    if args.model:
        api.add_space_variable(args.space, "WERKFLOW_LLM_MODEL", args.model)

    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(tmp))
        api.upload_folder(repo_id=args.space, repo_type="space", folder_path=tmp,
                          commit_message="Deploy WerkFlow API")
    owner, name = args.space.split("/")
    print(f"Uploaded. Build logs: https://huggingface.co/spaces/{args.space}")
    print(f"API URL (after the build): https://{owner.lower()}-{name.lower().replace('_', '-').replace('.', '-')}.hf.space")


if __name__ == "__main__":
    main()
