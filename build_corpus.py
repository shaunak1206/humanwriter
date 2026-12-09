#!/usr/bin/env python3
"""Step 4. Build the training set (spark -> real human text) and the grader set (human vs AI text).

Sources, all real human writing (run download_data.py first):
  tweet     Posel's writer_train_v5 (619 candid tweets, 64 accounts)              spark = his sparse spark
  reply     HC3 human answers: r/explainlikeimfive + finance StackExchange        spark = the question
  question  HC3 human questions                                                   spark = 3-6 content words
  essay     Ghostbuster human essays, cut to about 2200 characters               spark = the essay prompt
  story     Ghostbuster WritingPrompts human stories, cut to about 2000 chars    spark = opening content words
  email     Enron bodies (2000-2002), headers and forwards stripped              spark = subject + content words
  yours     data/my_train.jsonl + data/my_eval.jsonl from prepare_my_samples.py  spark = notes for each piece

Grader negatives (AI text on the same prompts): HC3 ChatGPT answers, 2026-model ELI5 answers, Ghostbuster AI essays
and stories, Posel's tweet negatives. Drafts from the untuned base model and from your own Stage 1 writer are added
later (train.py writes runs/<run>/negatives.jsonl).

  python build_corpus.py            # reads corpora_raw/, writes data/
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

from voice_config import VOICE, make_prompt_text

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CORP = ROOT / "corpora_raw"
rng = random.Random(2026)

STOP = set("""a an the and or but so of to in on at for from by with about as into like through after over between out against
during without before under around among is are was were be been being have has had do does did will would can could should may might
must shall i you he she it we they me him her us them my your his its our their this that these those what which who whom whose when where
why how not no nor if then than too very just also only even still really actually ever just there here all any each every some such own same
other another much many more most less few little lot lots get got gets getting make made makes go goes went going come came thing things
does doesn't dont don't isn't aren't wasn't can't cant won't wont im i'm its it's eli5 explain five please""".split())


def content_words(text: str, k: int = 6) -> str:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9'$%-]*", text) if w.lower() not in STOP and len(w) > 2]
    seen, out = set(), []
    for w in words:
        if w.lower() not in seen:
            seen.add(w.lower()); out.append(w)
        if len(out) >= k:
            break
    return " ".join(out)


def detok(t: str) -> str:
    t = re.sub(r"\s+n't\b", "n't", t)
    t = re.sub(r"\s+'\s*(s|t|re|ve|ll|d|m)\b", r"'\1", t)
    t = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', t)
    t = re.sub(r"\s+([,.!?;:%)\]])", r"\1", t)
    t = re.sub(r"([(\[$])\s+", r"\1", t)
    t = re.sub(r"(\w)\s+-\s+(\w)", r"\1-\2", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def clean_ok(t: str, lo: int, hi: int) -> bool:
    if not (lo <= len(t) <= hi):
        return False
    bad = ("URL_", "http", "www.", "&gt;", "&lt;", "&amp;", "[deleted]", "[removed]", "EDIT", "Edit:", "edit:", "r/", "u/", "\\n", "TL;DR", "tl;dr")
    return not any(b in t for b in bad)


def truncate_para(t: str, limit: int) -> str:
    t = t.strip()
    if len(t) <= limit:
        return t
    cut = t[:limit]
    for sep in ("\n\n", "\n", ". ", "! ", "? "):
        i = cut.rfind(sep)
        if i > limit * 0.55:
            return cut[: i + (1 if sep.strip() else 0)].strip()
    return cut.rsplit(" ", 1)[0] + "."


def row(src, fmt, spark, target, *, voice="generic", rid=None, extra=None):
    r = {"id": rid or f"{src}_{abs(hash(target)) % 10**9}", "source": src, "format": fmt, "voice": voice,
         "spark": spark, "target": target}
    if extra:
        r.update(extra)
    return r


def main():
    W_tr, W_ev, D_tr, D_ev = [], [], [], []

    # ---- tweets (Posel)
    DATA.mkdir(exist_ok=True)
    for fn, bucket in (("writer_train_v5.jsonl", W_tr), ("writer_eval_v5.jsonl", W_ev)):
        for r in map(json.loads, (CORP / fn).read_text().splitlines()):
            bucket.append(row("posel", "tweet", r["spark"], r["target_tweet"], rid=r["id"], extra={"author": r["author"]}))
    for fn, bucket in (("human_vs_ai_train_v5.jsonl", D_tr), ("human_vs_ai_eval_v5.jsonl", D_ev)):
        p = CORP / fn
        if p.exists():
            for r in map(json.loads, p.read_text().splitlines()):
                bucket.append({"text": r["text"], "label": r["label"], "source": r["source"], "format": "tweet", "group": r["group_id"]})

    # ---- replies + questions (HC3)
    eli = [json.loads(l) for l in (CORP / "hc3_reddit_eli5.jsonl").read_text().splitlines()]
    fin = [json.loads(l) for l in (CORP / "hc3_finance.jsonl").read_text().splitlines()]
    oqa = [json.loads(l) for l in (CORP / "hc3_open_qa.jsonl").read_text().splitlines()]
    rng.shuffle(eli); rng.shuffle(fin); rng.shuffle(oqa)

    def eli_q(q: str) -> str:
        q = q.replace("Please explain like I'm five.", "").strip()
        if " ELI5 :" in q:
            q = q.split(" ELI5 :")[0]
        return detok(q.replace("ELI5 :", "").replace("ELI5:", "").strip())

    replies, questions = [], []
    for r in eli:
        q = eli_q(r["question"])
        hs = [detok(a) for a in r["human_answers"]]
        hs = [a for a in hs if clean_ok(a, 150, 800) and a.count("*") < 3]
        if 25 <= len(q) <= 200 and clean_ok(q, 25, 200) and hs:
            ai = (r.get("chatgpt_answers") or [""])[0]
            replies.append(("hc3_eli5", q, hs[0], ai))
        if 25 <= len(q) <= 160 and clean_ok(q, 25, 160) and q.endswith("?") and len(questions) < 400:
            questions.append(("hc3_eli5", q))
        if len(replies) >= 420:
            break
    for r in fin:
        q = r["question"].strip(); h = r["human_answers"][0].strip()
        if 15 <= len(q) <= 160 and clean_ok(h, 150, 900) and len(replies) < 560:
            replies.append(("hc3_finance", q, h, (r.get("chatgpt_answers") or [""])[0]))
    for r in oqa:
        q = r["question"].strip()
        if 15 <= len(q) <= 120 and q.endswith("?") and len(questions) < 520:
            questions.append(("hc3_openqa", q))
    rng.shuffle(replies); rng.shuffle(questions)
    for i, (src, q, h, ai) in enumerate(replies[:470]):
        bucket, dbucket = (W_ev, D_ev) if i < 40 else (W_tr, D_tr)
        bucket.append(row(src, "reply", q, h, rid=f"{src}_r{i}"))
        gid = f"{src}_r{i}"
        dbucket.append({"text": h, "label": 1, "source": "human_" + src, "format": "reply", "group": gid})
        if ai and 80 <= len(ai) <= 2000:
            dbucket.append({"text": ai, "label": 0, "source": "ai_chatgpt_hc3", "format": "reply", "group": gid})
    for i, (src, q) in enumerate(questions[:200]):
        bucket, dbucket = (W_ev, D_ev) if i < 20 else (W_tr, D_tr)
        bucket.append(row(src, "question", content_words(q, 5), q, rid=f"{src}_q{i}"))
        dbucket.append({"text": q, "label": 1, "source": "human_" + src, "format": "question", "group": f"{src}_q{i}"})

    # 2026-model ELI5 answers as extra reply negatives
    hva = [json.loads(l) for l in (CORP / "eli5_hva_train.jsonl").read_text().splitlines()]
    hva = [r for r in hva if r.get("label") == "ai" and r.get("text") and 150 <= len(r["text"]) <= 2000]
    rng.shuffle(hva)
    for i, r in enumerate(hva[:420]):
        (D_ev if i < 60 else D_tr).append({"text": r["text"], "label": 0, "source": "ai_2026_" + r["model"].split("/")[-1][:24], "format": "reply", "group": r["question_id"]})

    # ---- essays (Ghostbuster: label 6 = human)
    gb = pd.read_parquet(CORP / "gb_essay_train.parquet")
    hum = gb[gb.label == 6].sample(frac=1.0, random_state=2026)
    n_e = 0
    for _, s in hum.iterrows():
        t = truncate_para(str(s.text), 2200); pr = str(s.prompt).strip()
        if len(t) < 700 or not pr or len(pr) > 220:
            continue
        bucket, dbucket = (W_ev, D_ev) if n_e < 20 else (W_tr, D_tr)
        rid = f"gb_essay_{s.filename}"
        bucket.append(row("ghostbuster", "essay", pr, t, rid=rid))
        dbucket.append({"text": t, "label": 1, "source": "human_ivypanda", "format": "essay", "group": rid})
        ai_rows = gb[(gb.filename == s.filename) & (gb.label != 6)]
        if len(ai_rows):
            a = ai_rows.sample(1, random_state=n_e).iloc[0]
            dbucket.append({"text": truncate_para(str(a.text), 2200), "label": 0, "source": "ai_gb_" + ["claude","gpt","gpt_p1","gpt_p2","gpt_sem","gpt_wr"][int(a.label)], "format": "essay", "group": rid})
        n_e += 1
        if n_e >= 220:
            break

    # ---- stories (WritingPrompts human)
    wp = pd.read_parquet(CORP / "gb_wp.parquet")
    hs = wp[wp.generated == False].sample(frac=1.0, random_state=7)
    ais = wp[wp.generated == True].sample(frac=1.0, random_state=7)
    n_s = 0
    for (_, s), (_, a) in zip(hs.iterrows(), ais.iterrows()):
        t = truncate_para(str(s.text), 2000)
        if len(t) < 500 or "http" in t:
            continue
        bucket, dbucket = (W_ev, D_ev) if n_s < 10 else (W_tr, D_tr)
        rid = f"wp_{n_s}"
        bucket.append(row("writingprompts", "story", content_words(t, 7), t, rid=rid))
        dbucket.append({"text": t, "label": 1, "source": "human_wp", "format": "story", "group": rid})
        dbucket.append({"text": truncate_para(str(a.text), 2000), "label": 0, "source": "ai_wp_" + str(a.model), "format": "story", "group": rid})
        n_s += 1
        if n_s >= 80:
            break

    # ---- emails (Enron)
    en = pd.read_parquet(CORP / "enron_0.parquet").sample(40000, random_state=11)
    n_m = 0
    for t in en.text:
        m = re.search(r"Subject:\s*(.*?)\n.*?Body:\s*\n(.*)", t, flags=re.S)
        if not m:
            continue
        subj, body = m.group(1).strip(), m.group(2).strip()
        for cut in ("-----Original Message-----", "---------------------- Forwarded", "From:", ">"):
            i = body.find(cut)
            if i > 0:
                body = body[:i].strip()
        body = re.sub(r"\n{3,}", "\n\n", body)
        if not (80 <= len(body) <= 700) or re.search(r"http|www\.|@|\bcc:|\bto:|unsubscribe|\.doc|\.xls|<<", body, flags=re.I):
            continue
        if subj.lower().startswith(("re: re", "fw", "fwd")) or len(subj) < 4 or len(subj) > 70:
            continue
        if sum(c.isupper() for c in body) / max(len(body), 1) > 0.2:
            continue
        subj = re.sub(r"^(re:|RE:)\s*", "", subj).strip()
        bucket, dbucket = (W_ev, D_ev) if n_m < 10 else (W_tr, D_tr)
        rid = f"enron_{n_m}"
        bucket.append(row("enron", "email", f"{subj}; {content_words(body, 5)}", body, rid=rid))
        dbucket.append({"text": body, "label": 1, "source": "human_enron", "format": "email", "group": rid})
        n_m += 1
        if n_m >= 130:
            break

    # ---- your own writing (optional): rows {id, format, spark, text} written by prepare_my_samples.py
    n_mine = 0
    for fn, bucket, dbucket in (("my_train.jsonl", W_tr, D_tr), ("my_eval.jsonl", W_ev, D_ev)):
        p = DATA / fn
        if not p.exists():
            continue
        if not VOICE:
            sys.exit("Found your samples in data/ but no voice.json. Copy voice.example.json to voice.json and set your name.")
        for r in map(json.loads, p.read_text().splitlines()):
            bucket.append(row("me", r["format"], r["spark"], r["text"], voice="me", rid=r["id"]))
            dbucket.append({"text": r["text"], "label": 1, "source": "human_me", "format": r["format"], "group": r["id"]})
            n_mine += 1
    print(f"your own samples: {n_mine}" + ("" if n_mine else "  (none found: the model will learn the generic human voice only)"))

    def dump(name, rows):
        (DATA / name).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    for r in W_tr + W_ev:
        r["prompt"] = make_prompt_text(r["format"], r["spark"], r["voice"])
    dump("writer_train.jsonl", W_tr); dump("writer_eval.jsonl", W_ev)
    dump("detector_train.jsonl", D_tr); dump("detector_eval.jsonl", D_ev)

    from collections import Counter
    print("WRITER train", len(W_tr), dict(Counter(r["format"] for r in W_tr)))
    print("WRITER eval ", len(W_ev), dict(Counter(r["format"] for r in W_ev)))
    print("DETECT train", len(D_tr), dict(Counter((r["format"], r["label"]) for r in D_tr)))
    print("DETECT eval ", len(D_ev), dict(Counter((r["format"], r["label"]) for r in D_ev)))
    import statistics
    for f in sorted({r["format"] for r in W_tr}):
        L = [len(r["target"]) for r in W_tr if r["format"] == f]
        print(f"  {f:9s} n={len(L):4d} chars median={int(statistics.median(L)):5d} max={max(L)}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        CORP = Path(sys.argv[1])
    main()
