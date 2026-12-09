#!/usr/bin/env python3
"""Step 10. Write with your fine-tuned model. Samples N drafts for a spark, drops the ones that break the style gate or drift from
the spark, optionally grades the rest with the detector, logic-checks the top ones, and prints them best first.

  python generate.py --format tweet --spark "shipping beats planning, lost two weeks to a roadmap doc"
  python generate.py --format reply --spark "why do planes fly so high?"
  python generate.py --format essay --voice me --spark "why I want to work on power electronics, solar car team"
  python generate.py --format email --spark "ask prof for a one day extension, lab report, was sick" --no-score

Formats: tweet, reply, question, email, paragraph, essay, story.   --voice me writes in your voice (voice.json).
Essays and stories sample 12 drafts at temperature 0.88 (see docs/METHODOLOGY.md for why; check yours with exp_temp.py).
--no-score skips the local detector (nothing heavy runs on the laptop).   --base uses the untuned model for comparison.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import warnings

warnings.filterwarnings("ignore")

import tinker

from tinker_common import (FREE_MINI, MAX_TOKENS, ROOT, SYSTEM, check_logic_faithful, load_env, make_prompt_text,
                           make_renderer, resolve, sample_chat, spark_faithfulness_ok)
from textnorm import normalize
from voice_gate import gate, gate_ok

LONG_TEMP = 0.88   # 0.76 reads as AI to GPTZero on long text; 0.95 passes too but fails the logic judge far more often


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", choices=list(MAX_TOKENS), required=True)
    ap.add_argument("--spark", required=True, help="rough notes, or the question to answer for --format reply")
    ap.add_argument("--voice", choices=["generic", "me"], default="generic")
    ap.add_argument("--n", type=int, default=None, help="drafts to sample; default 12 for essay and story, 8 for the rest")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=None,
                    help="default: 0.88 for essay and story, 0.76 for the rest. Long drafts sampled at 0.76 read as AI to GPTZero; "
                         "above about 1.0 they stop making sense")
    ap.add_argument("--run", default="humanwriter_v1")
    ap.add_argument("--checkpoint", default=None, help="tinker:// sampler path; default is the run's best checkpoint")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--no-logic", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    load_env()
    ck = a.checkpoint
    if not ck and not a.base:
        summ = json.loads((ROOT / "runs" / a.run / "summary.json").read_text())
        ck = summ.get("best_path") or summ.get("final_path") or summ["sft_path"]
    renderer = make_renderer()
    svc = tinker.ServiceClient()
    base = await resolve(svc.create_sampling_client_async(base_model=FREE_MINI))
    sampler = base if a.base else await resolve(svc.create_sampling_client_async(model_path=ck))

    prompt = make_prompt_text(a.format, a.spark, a.voice)
    long_form = a.format in ("essay", "story")
    if a.temperature is None:
        a.temperature = LONG_TEMP if long_form else 0.76
    if a.n is None:
        a.n = 12 if long_form else 8
    drafts = await sample_chat(sampler, renderer, SYSTEM, prompt, a.n, MAX_TOKENS[a.format], a.temperature)
    rows, seen = [], set()
    for d in drafts:
        d = normalize(d); key = " ".join(d.lower().split())
        if not d or key in seen:
            continue
        seen.add(key)
        sc, viols = gate(a.format, a.voice, d, prompt)
        rows.append({"draft": d, "gate_score": sc, "gate_ok": gate_ok(a.format, a.voice, sc), "violations": viols,
                     "faithful": spark_faithfulness_ok(a.spark, d), "p_human": None, "logic_ok": None})
    if not a.no_score and rows:
        from detector import load_detector
        with contextlib.redirect_stdout(sys.stderr):  # the grader prints progress; keep stdout clean for --json
            ps = load_detector().predict_p_human([r["draft"] for r in rows])
        for r, p in zip(rows, ps):
            r["p_human"] = p
    rows.sort(key=lambda r: (r["gate_ok"] and r["faithful"], r["p_human"] or 0.0, r["gate_score"]), reverse=True)
    if not a.no_logic:
        todo = [r for r in rows if r["gate_ok"] and r["faithful"]][:a.n if long_form else a.top + 2]
        for r, ok in zip(todo, await asyncio.gather(*[check_logic_faithful(base, renderer, prompt, r["draft"]) for r in todo])):
            r["logic_ok"] = ok
        rows.sort(key=lambda r: (r["gate_ok"] and r["faithful"], r["logic_ok"] is True, r["p_human"] or 0.0), reverse=True)
    rows = rows[:a.top]
    if a.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False)); return
    for i, r in enumerate(rows, 1):
        ph = "n/a" if r["p_human"] is None else f"{100 * r['p_human']:.0f}%"
        flags = [] if r["gate_ok"] else r["violations"][:4]
        print(f"\n--- draft {i}   human score {ph}   gate {'ok' if r['gate_ok'] else 'FAIL ' + str(flags)}   "
              f"logic {r['logic_ok']}   on topic {r['faithful']}\n{r['draft']}")
    if not rows:
        print("no usable drafts; try again or raise --n")


if __name__ == "__main__":
    asyncio.run(main())
