#!/usr/bin/env python3
"""Light multi-format detector for an 8 GB laptop.

Posel's three detectors (ModernBERT-base, RoBERTa-base, DeBERTa-v3-large) are tweet-only and fail on essays and stories.
Fine-tuning them locally made the laptop lag, so here they stay frozen: each model is loaded alone, run forward-only to get
a mean-pooled embedding plus its own human logit, and unloaded. A small logistic head per model is then fitted on the
multi-format human-vs-AI set (plus Inkling base / SFT-writer drafts as adversarial negatives). The heads are ensembled with
Posel's weights, renormalised over the models in use. Label 1 = human, as in his code.

  python probe.py extract --models roberta_base modernbert_base [--extra runs/x/negatives.jsonl]
  python probe.py fit --name v1 --models roberta_base modernbert_base [--extra runs/x/negatives.jsonl]
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from textnorm import is_copy, normalize

ROOT = Path(__file__).resolve().parent
POSEL_ROOT = ROOT / "detector" / "human_detector_v5"
PROBE_ROOT = ROOT / "detector_probe"
CACHE = PROBE_ROOT / "cache"
MAX_LEN = 320
POSEL_W = {"modernbert_base": 0.40, "deberta_v3_large": 0.35, "roberta_base": 0.25}


def h(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


def device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


@torch.no_grad()
def extract(model_name: str, texts: list[str], batch: int = 8, pause: float = 0.0, verbose: bool = False) -> np.ndarray:
    """Forward-only features for one frozen detector: [mean-pooled last hidden state, human logit]. Loads then frees it."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(2)
    dev = device()
    tok = AutoTokenizer.from_pretrained(POSEL_ROOT / model_name)
    is_db = model_name == "deberta_v3_large"
    if is_db:
        from detector import DB_BASE, DebertaMeanPoolDetector
        mod = DebertaMeanPoolDetector(DB_BASE)
        mod.load_state_dict(torch.load(POSEL_ROOT / model_name / "state_dict.pt", map_location="cpu"))
    else:
        mod = AutoModelForSequenceClassification.from_pretrained(POSEL_ROOT / model_name)
    mod.to(dev).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    t0 = time.time()
    for bi, s in enumerate(range(0, len(order), batch)):
        idx = order[s:s + batch]
        enc = tok([texts[i] or " " for i in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        if is_db:
            hid = mod.model(input_ids=ids, attention_mask=am)[0]
        else:
            o = mod(input_ids=ids, attention_mask=am, output_hidden_states=True)
            hid = o.hidden_states[-1]
        m = am.unsqueeze(-1).float()
        pooled = (hid.float() * m).sum(1) / m.sum(1).clamp(min=1e-9)
        logit = mod.classifier(pooled).view(-1, 1) if is_db else (o.logits[:, 1] - o.logits[:, 0]).view(-1, 1)
        feats = torch.cat([pooled, logit.float()], dim=1).cpu().numpy().astype(np.float16)
        for j, i in enumerate(idx):
            out[i] = feats[j]
        if verbose and bi % 50 == 0:
            print(f"  [{model_name}] {s + len(idx)}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
        if pause:
            time.sleep(pause)
    del mod
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    return np.stack(out) if out else np.zeros((0, 1), dtype=np.float16)


def cache_load(model_name: str) -> dict[str, np.ndarray]:
    p = CACHE / f"{model_name}.npz"
    if not p.exists():
        return {}
    z = np.load(p, allow_pickle=False)
    return dict(zip(z["keys"].tolist(), z["feats"]))


def cache_save(model_name: str, d: dict[str, np.ndarray]) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = sorted(d)
    tmp = CACHE / f"{model_name}.tmp.npz"
    np.savez(tmp, keys=np.array(keys), feats=np.stack([d[k] for k in keys]).astype(np.float16))
    tmp.replace(CACHE / f"{model_name}.npz")


def features_cached(model_name: str, texts: list[str], chunk: int = 600, pause: float = 0.0) -> np.ndarray:
    """Cached extraction, saved every `chunk` texts so an interruption loses little."""
    c = cache_load(model_name)
    todo = sorted({t for t in texts if h(t) not in c}, key=len)
    if todo:
        print(f"[{model_name}] extracting {len(todo)} new texts ({len(texts) - len(todo)} cached)", flush=True)
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        f = extract(model_name, part, pause=pause, verbose=True)
        c.update({h(t): f[i] for i, t in enumerate(part)})
        cache_save(model_name, c)
    return np.stack([c[h(t)] for t in texts]).astype(np.float32)


# ------------------------------------------------------------------ logistic head

def auc(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):  # average ranks over ties
        mk = allv == v
        if mk.sum() > 1:
            ranks[mk] = ranks[mk].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_head(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float) -> dict:
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32); wt = torch.tensor(w / w.sum(), dtype=torch.float32)
    W = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(Xt @ W + b, yt, reduction="none") * wt).sum() + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32), "W": W.detach().numpy(), "b": float(b.item())}


def head_predict(hd: dict, X: np.ndarray) -> np.ndarray:
    z = ((X - hd["mu"]) / hd["sd"]) @ hd["W"] + hd["b"]
    return 1.0 / (1.0 + np.exp(-z))


def cell_weights(rows: list[dict]) -> np.ndarray:
    """Every format gets the same total weight and, inside a format, humans and AI get half each, so 2,500 tweets do
    not drown out 140 stories."""
    n = defaultdict(int)
    for r in rows:
        n[(r["format"], r["label"])] += 1
    labels_in = defaultdict(set)
    for f, l in n:
        labels_in[f].add(l)
    return np.array([1.0 / (n[(r["format"], r["label"])] * len(labels_in[r["format"]])) for r in rows])


def load_rows(extra: list[str]) -> tuple[list[dict], list[dict]]:
    jl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    train, ev = jl(ROOT / "data" / "detector_train.jsonl"), jl(ROOT / "data" / "detector_eval.jsonl")
    gold = {r["id"]: r["target"] for r in jl(ROOT / "data" / "writer_train.jsonl")}
    for e in extra:
        rows = [r for r in jl(e) if len(r["text"].strip()) >= 12]
        n0 = len(rows)
        # a draft that reproduces the real human text for its spark is not an AI example
        rows = [r for r in rows if not is_copy(r["text"], gold.get(r["group"].removesuffix("_me"), ""))]
        print(f"[{Path(e).name}] {n0} drafts, {n0 - len(rows)} dropped as copies of the human original", flush=True)
        groups = sorted({r["group"] for r in rows})
        random.Random(7).shuffle(groups)
        held = set(groups[:max(1, int(0.15 * len(groups)))])  # held-out sparks, so eval negatives are unseen
        train += [r for r in rows if r["group"] not in held]
        ev += [r for r in rows if r["group"] in held]
    for r in train + ev:
        r["text"] = normalize(r["text"])
    seen, tr = set(), []
    for r in train:
        if r["text"] not in seen:
            seen.add(r["text"]); tr.append(r)
    return tr, ev


def report(rows: list[dict], p: np.ndarray) -> dict:
    y = np.array([r["label"] for r in rows])
    out = {"all": round(100 * auc(y, p), 1)}
    for f in sorted({r["format"] for r in rows}):
        mk = np.array([r["format"] == f for r in rows])
        a = auc(y[mk], p[mk])
        out[f] = None if np.isnan(a) else round(100 * a, 1)
    return out


def cmd_fit(a) -> None:
    train, ev = load_rows(a.extra)
    ytr = np.array([r["label"] for r in train]); w = cell_weights(train)
    print(f"train {len(train)} eval {len(ev)}", flush=True)
    heads, ptr, pev = {}, {}, {}
    for m in a.models:
        Xtr = features_cached(m, [r["text"] for r in train], pause=a.pause)
        Xev = features_cached(m, [r["text"] for r in ev], pause=a.pause)
        if a.cmd == "extract":
            continue
        heads[m] = fit_head(Xtr, ytr, w, a.l2)
        ptr[m], pev[m] = head_predict(heads[m], Xtr), head_predict(heads[m], Xev)
        raw = 1 / (1 + np.exp(-Xev[:, -1]))
        print(f"[{m}] eval AUC head {report(ev, pev[m])}\n{' ' * (len(m) + 3)}Posel raw {report(ev, raw)}", flush=True)
    if a.cmd == "extract":
        return
    tot = sum(POSEL_W[m] for m in a.models)
    wts = {m: POSEL_W[m] / tot for m in a.models}
    ens_ev = sum(wts[m] * pev[m] for m in a.models)
    rep = report(ev, ens_ev)
    yev = np.array([r["label"] for r in ev])
    by_src = defaultdict(list)
    for r, p in zip(ev, ens_ev):
        by_src[r["source"]].append(p)
    src = {k: [len(v), round(float(np.mean(v)), 3)] for k, v in sorted(by_src.items())}
    print(f"[ensemble {wts}] eval AUC {rep}\n  acc@0.5 {round(100 * float(((ens_ev >= 0.5) == yev).mean()), 1)}\n  mean p_human by source {json.dumps(src)}", flush=True)
    d = PROBE_ROOT / a.name
    d.mkdir(parents=True, exist_ok=True)
    for m, hd in heads.items():
        np.savez(d / f"{m}.npz", mu=hd["mu"], sd=hd["sd"], W=hd["W"], b=np.array([hd["b"]], dtype=np.float32))
    (d / "meta.json").write_text(json.dumps({"models": a.models, "weights": wts, "eval_auc": rep, "by_source": src,
                                             "n_train": len(train), "n_eval": len(ev), "extra": a.extra, "l2": a.l2}, indent=2))
    (d / "DONE").write_text("ok")
    print(f"saved {d}", flush=True)


class ProbeEnsemble:
    """Drop-in for SuperEnsemble: predict_p_human(texts). One frozen model in memory at a time."""

    def __init__(self, name: str | None = None, pause: float = 0.0):
        cands = sorted(p.parent for p in PROBE_ROOT.glob("*/DONE"))
        d = PROBE_ROOT / name if name else cands[-1]
        meta = json.loads((d / "meta.json").read_text())
        self.models, self.weights, self.pause = meta["models"], meta["weights"], pause
        self.heads = {}
        for m in self.models:
            z = np.load(d / f"{m}.npz")
            self.heads[m] = {"mu": z["mu"], "sd": z["sd"], "W": z["W"], "b": float(z["b"][0])}
        self.dirs = {"probe": str(d.relative_to(ROOT)), "models": ",".join(self.models), "eval_auc_all": meta["eval_auc"]["all"]}

    def predict_parts(self, texts: list[str], batch_size: int = 8) -> dict[str, list[float]]:
        parts = {}
        ens = np.zeros(len(texts))
        for m in self.models:
            p = head_predict(self.heads[m], features_cached(m, texts, pause=self.pause)) if texts else np.zeros(0)
            parts[m] = [round(float(x), 4) for x in p]
            ens += self.weights[m] * p
        parts["ens"] = [round(float(x), 4) for x in ens]
        return parts

    def predict_p_human(self, texts: list[str], batch_size: int = 8) -> list[float]:
        return self.predict_parts(texts)["ens"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "fit"])
    ap.add_argument("--name", default="v1")
    ap.add_argument("--models", nargs="+", default=["roberta_base", "modernbert_base"])
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--l2", type=float, default=0.02)
    ap.add_argument("--pause", type=float, default=0.05, help="seconds to rest between batches, to keep the laptop usable")
    cmd_fit(ap.parse_args())
