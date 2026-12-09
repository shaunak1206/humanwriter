#!/usr/bin/env python3
"""Step 2. Download the public human-writing corpora and the detector models the grader is built on.

Everything comes from the Hugging Face Hub. Nothing here needs an account or a key.

  python download_data.py            # corpora (about 300 MB) + two detector models (about 1.1 GB)
  python download_data.py --check    # only confirm every file still exists on the Hub, download nothing
  python download_data.py --no-detector

What it fetches, and under which license:
  Hello-SimpleAI/HC3                 human answers and questions (ELI5, finance, open QA)    CC BY-SA 4.0
  mild-rgb/eli5-human-vs-ai          answers from 2026 models, used as grader negatives       CC BY 4.0
  polsci/ghostbuster-essay-cleaned   human essays + AI essays on the same prompt              CC BY 3.0
  acmc/ghostbuster_wp                human WritingPrompts stories + AI stories                see dataset page
  snoop2head/enron_aeslc_emails      Enron emails                                             see dataset page
  poseljacob/tweet-human-vs-ai-v5    Jacob Posel's 619 human tweets with sparks               MIT
  poseljacob/Inkling-2-Mini-tweet-v5 his tweet detector models (RoBERTa-base, ModernBERT-base) MIT

The corpora are only used to train your own model. Do not redistribute them from your copy of this repo
(corpora_raw/ and data/ are in .gitignore for that reason).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORP = ROOT / "corpora_raw"

# (repo, file in repo, local name)
FILES = [
    ("Hello-SimpleAI/HC3", "reddit_eli5.jsonl", "hc3_reddit_eli5.jsonl"),
    ("Hello-SimpleAI/HC3", "finance.jsonl", "hc3_finance.jsonl"),
    ("Hello-SimpleAI/HC3", "open_qa.jsonl", "hc3_open_qa.jsonl"),
    ("mild-rgb/eli5-human-vs-ai", "train.jsonl", "eli5_hva_train.jsonl"),
    ("polsci/ghostbuster-essay-cleaned", "data/train-00000-of-00001.parquet", "gb_essay_train.parquet"),
    ("acmc/ghostbuster_wp", "data/train-00000-of-00001.parquet", "gb_wp.parquet"),
    ("snoop2head/enron_aeslc_emails", "data/train-00000-of-00003-e84eb6663f20c00e.parquet", "enron_0.parquet"),
    ("poseljacob/tweet-human-vs-ai-v5", "writer_train_v5.jsonl", "writer_train_v5.jsonl"),
    ("poseljacob/tweet-human-vs-ai-v5", "writer_eval_v5.jsonl", "writer_eval_v5.jsonl"),
    ("poseljacob/tweet-human-vs-ai-v5", "human_vs_ai_train_v5.jsonl", "human_vs_ai_train_v5.jsonl"),
    ("poseljacob/tweet-human-vs-ai-v5", "human_vs_ai_eval_v5.jsonl", "human_vs_ai_eval_v5.jsonl"),
]
DETECTOR_REPO = "poseljacob/Inkling-2-Mini-tweet-v5"
DETECTOR_PATTERNS = ["human_detector_v5/roberta_base/*", "human_detector_v5/modernbert_base/*"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only verify the files exist on the Hub")
    ap.add_argument("--no-detector", action="store_true", help="skip the detector models")
    ap.add_argument("--full-detector", action="store_true", help="also fetch DeBERTa-v3-large (1.7 GB; not needed)")
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    if a.check:
        api, bad = HfApi(), 0
        for repo, fn, _ in FILES:
            ok = api.file_exists(repo, fn, repo_type="dataset")
            bad += not ok
            print(f"{'ok     ' if ok else 'MISSING'} {repo}/{fn}")
        for pat in DETECTOR_PATTERNS:
            fn = pat.replace("*", "config.json")
            ok = api.file_exists(DETECTOR_REPO, fn)
            bad += not ok
            print(f"{'ok     ' if ok else 'MISSING'} {DETECTOR_REPO}/{fn}")
        sys.exit(1 if bad else 0)

    CORP.mkdir(exist_ok=True)
    for repo, fn, local in FILES:
        dst = CORP / local
        if dst.exists() and dst.stat().st_size > 0:
            print(f"have   {local}")
            continue
        print(f"get    {repo}/{fn}", flush=True)
        src = hf_hub_download(repo, fn, repo_type="dataset")
        shutil.copyfile(src, dst)
    if not a.no_detector:
        pats = DETECTOR_PATTERNS + (["human_detector_v5/deberta_v3_large/*"] if a.full_detector else [])
        print(f"get    {DETECTOR_REPO} detector models", flush=True)
        snapshot_download(DETECTOR_REPO, allow_patterns=pats, local_dir=str(ROOT / "detector"))
    print("\ndone. Next: python prepare_my_samples.py (optional), then python build_corpus.py")


if __name__ == "__main__":
    main()
