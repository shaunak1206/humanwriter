#!/usr/bin/env python3
"""Step 3 (optional, but it is the point). Turn your own writing into training samples.

Put your writing in my_voice/. See my_voice/README.md and docs/WHAT_TO_UPLOAD.md for what to pick.
Two ways to add it, and you can mix them:

  1. Text files, one piece per file, in a folder named for the format:
       my_voice/paragraph/why-i-like-robotics.txt
       my_voice/email/extension-request.txt
       my_voice/reply/answer-about-internships.txt
     A .txt directly in my_voice/ counts as a paragraph.
     Optional: a file with the same name ending in .spark.txt holds your own rough notes for that piece.

  2. my_voice/samples.jsonl, one JSON object per line: {"format": "email", "text": "...", "spark": "..."}
     ("spark" is optional). The page at the project site builds this file for you in the browser.

Every training sample needs a "spark": the rough notes someone might jot down before writing the piece. If you did
not write one, the untuned base model on Tinker writes it from your text (free, a few seconds per piece).
Use --no-tinker to build sparks from the piece's own key words instead (worse, but fully offline).

  python prepare_my_samples.py
  python prepare_my_samples.py --no-tinker
  python prepare_my_samples.py --check        # only report what was found and what is missing

Writes data/my_train.jsonl and data/my_eval.jsonl. About 1 in 7 pieces is held out for evaluation.
Your writing never leaves your machine except for the spark step, which sends each piece to Tinker.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

from textnorm import normalize
from voice_config import VOICE

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
MY = ROOT / "my_voice"
DATA = ROOT / "data"
FORMATS = ("tweet", "reply", "question", "email", "paragraph", "essay", "story")
# characters; the same limits the style gate uses for model drafts
LENGTHS = {"tweet": (35, 650), "question": (12, 240), "reply": (60, 1500), "email": (40, 1300),
           "paragraph": (120, 1800), "essay": (500, 4800), "story": (300, 4200)}
TRAIN_CAP = {"essay": 2200, "story": 2000}   # long pieces are cut at a paragraph or sentence end, as the corpora are

SPARK_SYSTEM = (
    "You turn a finished piece of writing into the rough notes its author might have jotted down before writing it. "
    "Output 8 to 25 words of lowercase fragments separated by commas. Keep the point, the key facts, names and numbers. "
    "Do not copy whole sentences and do not add anything that is not in the text. If the piece answers a question, "
    "start the notes with that question. Output only the notes."
)

AI_TELLS = re.compile(r"\bdelve\b|\btapestry\b|\bit'?s important to note\b|\bin today'?s\b|\bleverag|\bseamless|—", re.I)


def truncate(t: str, limit: int) -> str:
    if len(t) <= limit:
        return t
    cut = t[:limit]
    for sep in ("\n\n", "\n", ". ", "! ", "? "):
        i = cut.rfind(sep)
        if i > limit * 0.55:
            return cut[: i + (1 if sep.strip() else 0)].strip()
    return cut.rsplit(" ", 1)[0] + "."


def key_words(text: str, k: int = 10) -> str:
    from build_corpus import content_words
    return content_words(text, k).lower()


def collect() -> list[dict]:
    rows = []
    if not MY.exists():
        return rows
    for p in sorted(MY.rglob("*.txt")):
        if p.name.endswith(".spark.txt") or p.name.lower().startswith("readme"):
            continue
        fmt = p.parent.name if p.parent != MY else "paragraph"
        if fmt not in FORMATS:
            print(f"skip   {p.relative_to(ROOT)}: folder '{fmt}' is not a format ({', '.join(FORMATS)})")
            continue
        sp = p.with_name(p.stem + ".spark.txt")
        rows.append({"format": fmt, "text": p.read_text(encoding="utf-8", errors="replace"),
                     "spark": sp.read_text(encoding="utf-8").strip() if sp.exists() else "", "from": str(p.relative_to(MY))})
    jl = MY / "samples.jsonl"
    if jl.exists():
        for n, line in enumerate(jl.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            fmt = r.get("format", "paragraph")
            if fmt not in FORMATS:
                print(f"skip   samples.jsonl line {n}: format '{fmt}' is not one of {', '.join(FORMATS)}")
                continue
            rows.append({"format": fmt, "text": str(r.get("text", "")), "spark": str(r.get("spark", "")).strip(),
                         "from": f"samples.jsonl:{n}"})
    out, seen = [], set()
    for r in rows:
        t = normalize(r["text"])
        t = truncate(t, TRAIN_CAP.get(r["format"], 10 ** 9))
        lo, hi = LENGTHS[r["format"]]
        key = " ".join(t.lower().split())
        if key in seen:
            print(f"skip   {r['from']}: duplicate"); continue
        if len(t) < lo:
            print(f"skip   {r['from']}: too short for a {r['format']} ({len(t)} characters, need {lo})"); continue
        if len(t) > hi:
            print(f"skip   {r['from']}: too long for a {r['format']} ({len(t)} characters, limit {hi}). Split it or file it as an essay."); continue
        if AI_TELLS.search(t):
            print(f"note   {r['from']}: has a phrase or dash that AI text overuses. Keep it only if you really wrote it yourself.")
        seen.add(key)
        r["text"] = t
        r["id"] = "me_" + hashlib.sha1(key.encode()).hexdigest()[:10]
        out.append(r)
    return out


def report(rows: list[dict]) -> None:
    by = Counter(r["format"] for r in rows)
    words = sum(len(r["text"].split()) for r in rows)
    print(f"\nfound {len(rows)} usable pieces, {words} words: " + ", ".join(f"{f} {by[f]}" for f in FORMATS if by[f]))
    if len(rows) < 15:
        print("  That is thin. Aim for 20 to 40 pieces. Under 15 the model picks up little of your voice.")
    elif len(rows) > 120:
        print("  More than about 120 pieces starts to crowd out the general human corpus. Consider keeping your best 60.")
    if by and max(by.values()) == len(rows) and len(rows) >= 10:
        print("  Every piece is the same format. That works (the pipeline carries your voice to other formats by mining),")
        print("  but two or three formats, for example paragraphs plus emails, give a steadier result.")
    if not VOICE:
        print("  No voice.json yet. Copy voice.example.json to voice.json and put your name and a one-line style note in it.")


async def make_sparks(rows: list[dict]) -> None:
    import tinker
    from tinker_common import FREE_MINI, load_env, make_renderer, resolve, sample_chat
    load_env()
    renderer = make_renderer()
    base = await resolve(tinker.ServiceClient().create_sampling_client_async(base_model=FREE_MINI))
    sem = asyncio.Semaphore(6)

    async def one(r):
        s = ""
        for cap in (200, 600):                 # the base model sometimes thinks past the first limit; try once more
            async with sem:
                outs = await sample_chat(base, renderer, SPARK_SYSTEM, f"Format: {r['format']}\n\nText:\n{r['text'][:2400]}", 1, cap, 0.3)
            s = re.sub(r"\s+", " ", (outs[0] if outs else "")).strip().strip('"')
            if 3 <= len(s.split()) <= 45:
                break
        r["spark"] = s if 3 <= len(s.split()) <= 45 else key_words(r["text"])
        print(f"spark  {r['from']}: {r['spark'][:90]}", flush=True)

    await asyncio.gather(*[one(r) for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-tinker", action="store_true", help="build missing sparks from key words, offline")
    ap.add_argument("--check", action="store_true", help="report only, write nothing")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rows = collect()
    report(rows)
    if a.check or not rows:
        if not rows:
            print("nothing to do. Add your writing to my_voice/ (see my_voice/README.md).")
        return
    if not VOICE:
        sys.exit("\nStopped: create voice.json first (copy voice.example.json).")
    need = [r for r in rows if not r["spark"]]
    if need and a.no_tinker:
        for r in need:
            r["spark"] = key_words(r["text"])
    elif need:
        print(f"\nwriting sparks for {len(need)} pieces with the base model on Tinker ...", flush=True)
        asyncio.run(make_sparks(need))
    rng = random.Random(a.seed)
    ev_ids = set()
    by = {}
    for r in rows:
        by.setdefault(r["format"], []).append(r)
    for f, rs in by.items():                    # hold out about 1 in 7 per format, never from a format with under 6
        rs = sorted(rs, key=lambda r: r["id"]); rng.shuffle(rs)
        ev_ids |= {r["id"] for r in rs[:len(rs) // 7]} if len(rs) >= 6 else set()
    DATA.mkdir(exist_ok=True)
    keep = lambda r: {"id": r["id"], "format": r["format"], "spark": r["spark"], "text": r["text"]}
    tr = [keep(r) for r in rows if r["id"] not in ev_ids]
    ev = [keep(r) for r in rows if r["id"] in ev_ids]
    (DATA / "my_train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tr), encoding="utf-8")
    (DATA / "my_eval.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ev), encoding="utf-8")
    print(f"\nwrote data/my_train.jsonl ({len(tr)}) and data/my_eval.jsonl ({len(ev)}). Read a few sparks and fix any that are wrong.")
    print("Next: python build_corpus.py")


if __name__ == "__main__":
    main()
