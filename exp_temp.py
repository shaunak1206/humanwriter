#!/usr/bin/env python3
"""Step 9 (optional). Find the sampling temperature for essays and stories.

Long drafts sampled too cold read as AI; too hot and they stop making sense while the grader still scores them high.
Samples essays and stories from a checkpoint at several temperatures, gates them, scores them, prints a table.

  python exp_temp.py --checkpoint tinker://... --temps 0.76 0.95 1.1 --n 6 --essays 6 --stories 4 --out runs/x/exp_temp.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import warnings

warnings.filterwarnings("ignore")

import tinker

from textnorm import normalize
from tinker_common import (FREE_MINI, ROOT, check_logic_faithful, load_env, load_jsonl, make_renderer, resolve,
                           spark_faithfulness_ok, write_drafts)
from voice_gate import gate, gate_ok


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--run", default="humanwriter_v1")
    ap.add_argument("--temps", type=float, nargs="+", default=[0.76, 0.95, 1.1])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--essays", type=int, default=6)
    ap.add_argument("--stories", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--logic", action="store_true", help="also run the logic judge on every clean draft")
    a = ap.parse_args()
    load_env()
    ck = a.checkpoint or json.loads((ROOT / "runs" / a.run / "summary.json").read_text())["best_path"]
    ev = load_jsonl(ROOT / "data" / "writer_eval.jsonl")
    rows = [r for r in ev if r["format"] == "essay"][:a.essays] + [r for r in ev if r["format"] == "story"][:a.stories]
    renderer = make_renderer()
    svc = tinker.ServiceClient()
    sampler = await resolve(svc.create_sampling_client_async(model_path=ck))
    sem = asyncio.Semaphore(8)
    base = await resolve(svc.create_sampling_client_async(base_model=FREE_MINI)) if a.logic else None
    prompts = {r["id"]: r["prompt"] for r in rows}

    async def one(r, t):
        async with sem:
            outs = await write_drafts(sampler, renderer, r, a.n, t)
        res = []
        for d in outs:
            d = normalize(d)
            if not d:
                continue
            sc, viols = gate(r["format"], r["voice"], d, r["prompt"])
            res.append({"id": r["id"], "format": r["format"], "temp": t, "draft": d, "gate_ok": gate_ok(r["format"], r["voice"], sc),
                        "violations": viols, "faithful": spark_faithfulness_ok(r["spark"], d)})
        return res

    items = [x for chunk in await asyncio.gather(*[one(r, t) for r in rows for t in a.temps]) for x in chunk]
    print(f"sampled {len(items)} drafts", flush=True)
    if a.logic:
        async def lg(it):
            async with sem:
                it["logic_ok"] = await check_logic_faithful(base, renderer, prompts[it["id"]], it["draft"])
        await asyncio.gather(*[lg(it) for it in items if it["gate_ok"] and it["faithful"]])
    from detector import load_detector
    for it, p in zip(items, load_detector().predict_p_human([it["draft"] for it in items])):
        it["p_human"] = p
    print(f"{'format':7s} {'temp':>5s} {'n':>3s} {'mean':>6s} {'median':>6s} {'max':>6s} {'>=0.5':>6s} {'gate':>5s} {'best/spark':>10s} {'chars':>6s} {'logic':>6s} {'usable':>6s}")
    for f in ("essay", "story"):
        for t in a.temps:
            sub = [it for it in items if it["format"] == f and it["temp"] == t]
            if not sub:
                continue
            ps = [it["p_human"] for it in sub]
            best = {}
            for it in sub:
                if it["gate_ok"] and it["faithful"]:
                    best[it["id"]] = max(best.get(it["id"], 0.0), it["p_human"])
            print(f"{f:7s} {t:5.2f} {len(sub):3d} {statistics.mean(ps):6.3f} {statistics.median(ps):6.3f} {max(ps):6.3f} "
                  f"{sum(p >= 0.5 for p in ps) / len(ps):6.2f} {sum(it['gate_ok'] for it in sub) / len(sub):5.2f} "
                  f"{(statistics.mean(best.values()) if best else 0):10.3f} {statistics.mean(len(it['draft']) for it in sub):6.0f} "
                  f"{sum(1 for it in sub if it.get('logic_ok')) / max(1, sum(1 for it in sub if 'logic_ok' in it)):6.2f} "
                  f"{sum(1 for it in sub if it.get('logic_ok') and it['p_human'] >= 0.5) / len(sub):6.2f}", flush=True)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(json.dumps(items, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
