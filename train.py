#!/usr/bin/env python3
"""Steps 6 and 8. Jacob Posel's 3-stage human-voice writer on Tinker's free Inkling-2-Mini, extended from tweets to
seven formats and to your own voice.

Stage 1  SFT on real human writing: tweets, replies, questions, emails, essays, stories, plus your own samples
         (repeated voice.json "weight" times) under "Voice: <your name>".
         Then it writes drafts from the untuned base model and from this Stage 1 writer to runs/<run>/negatives.jsonl,
         so the grader can learn what both sound like.
Stage 2  ReST mining: N drafts per spark -> style gate + stays on the spark -> grader (per-format threshold) ->
         logic and faithfulness judge (base model, temperature 0) -> the best surviving draft per spark is a "winner".
         If you have a voice, it also mines drafts in your voice for replies, questions, emails, essays and for
         paragraphs on topics you never wrote about, so your voice carries to every format without leaning harder on
         your few samples.
Stage 3  Joint SFT from scratch on the human text + winners x2. Evaluation on held-out sparks per format.

  python train.py --stage sft      # Stage 1 (Tinker only, nothing heavy runs locally)
  python probe.py fit --name v1 --extra runs/humanwriter_v1/negatives.jsonl
  python train.py --stage rest     # Stages 2 and 3
  python train.py --dry-run        # no Tinker, fake sampler and grader, tiny subset: checks the plumbing

Resumable: every phase writes its result to runs/<run>/ and is skipped on the next start. Training saves Tinker state
after each epoch, so a shutdown costs at most one epoch.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from collections import defaultdict, deque
from pathlib import Path

from tinker_common import (FREE_MINI, ROOT, VOICE, build_sft_datum, check_logic_faithful, load_env, load_jsonl,
                           make_prompt_text, make_renderer, resolve, spark_faithfulness_ok, write_drafts)
from textnorm import JUNK_EMAIL, is_copy, normalize
from voice_gate import gate, gate_ok

DATA = ROOT / "data"
FORMATS = ("tweet", "reply", "question", "email", "paragraph", "essay", "story")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jread(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def jwrite(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(p)


def as_me(r: dict) -> dict:
    """The same spark, asked for in your voice."""
    return {**r, "id": r["id"] + "_me", "voice": "me", "prompt": make_prompt_text(r["format"], r["spark"], "me")}


def as_me_par(r: dict) -> dict:
    """A fresh topic for a paragraph in your voice. Your own sparks are memorised after Stage 1, so new training text
    in your voice has to come from topics you never wrote about."""
    return {**r, "id": r["id"] + "_mep", "format": "paragraph", "voice": "me",
            "prompt": make_prompt_text("paragraph", r["spark"], "me")}


def with_voice(rows: list[dict], counts: dict, rng, fn=None) -> list[dict]:
    """Rows re-asked in your voice, or nothing when no voice is configured."""
    return [(fn or as_me)(r) for r in stratified([r for r in rows if r["voice"] != "me"], counts, rng)] if VOICE else []


def sft_pair(renderer, r: dict):
    """(Datum, n_target_tokens); the token count turns Tinker's summed loss into loss per token for the log."""
    return build_sft_datum(renderer, r["prompt"], r["target"]), len(renderer.tokenizer.encode(r["target"]))


def gold_filter(rows: list[dict]) -> list[dict]:
    """Posel's tweets were pre-gated by him and your own text is kept verbatim; other formats must pass the gate so the
    writer never learns em-dashes, 'In conclusion,' or antithesis from the corpus."""
    out = []
    for r in rows:
        if r["voice"] == "me" or (r["format"] == "tweet" and r["source"] == "posel"):
            out.append(r); continue
        sc, _ = gate(r["format"], r["voice"], r["target"], r["prompt"], check_lines=False)  # that rule is for model drafts
        if sc == 1.0:
            out.append(r)
    return out


def stratified(rows, counts: dict, rng) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["format"]].append(r)
    out = []
    for f, k in counts.items():
        pool = list(by.get(f, [])); rng.shuffle(pool); out.extend(pool[:k])
    return out


class FakeSampler:
    """--dry-run stand-in: echoes lightly varied human targets and approves every logic check."""
    def __init__(self, rows):
        self.by = {r["prompt"]: r["target"] for r in rows}
        if VOICE:
            self.by.update({as_me(r)["prompt"]: r["target"] + " also this is new" for r in rows})

    def fake(self, system, user, n):
        if "strict editor" in system:
            return ['{"makes_sense": true, "faithful": true}']
        t = self.by.get(user, "this is a placeholder draft about " + user[-60:])
        return [t if i == 0 else t + " " + "really " * i for i in range(n)]


class FakeDetector:
    dirs = {"fake": "fake"}
    def predict_p_human(self, texts, batch_size=24):
        return [round(0.35 + 0.6 * ((hash(t) % 1000) / 1000), 4) for t in texts]


async def run_epoch(tc, datums, idxs, batch, lr_now, tag, ep):
    """One pass. Each step's forward_backward and optim_step are submitted together, and the next step is submitted
    before the previous result is awaited, so no Tinker clock cycle is wasted."""
    from tinker import types
    pending, losses, t0 = deque(), [], time.time()
    n_steps = (len(idxs) + batch - 1) // batch

    async def finish():
        si, fb_f, op_f, ntok = pending.popleft()
        res = await resolve(fb_f)
        await resolve(op_f)
        m = getattr(res, "metrics", None) or {}
        if "loss:sum" in m and ntok:
            losses.append(float(m["loss:sum"]) / ntok)
        if si % 20 == 0:
            log(f"  [{tag} ep {ep}] step {si}/{n_steps} {time.time() - t0:.0f}s" + (f" loss/tok~{statistics.mean(losses[-20:]):.3f}" if losses else ""))

    for si, start in enumerate(range(0, len(idxs), batch), 1):
        bd = [datums[i] for i in idxs[start:start + batch]]
        fb_f = await tc.forward_backward_async([d for d, _ in bd], loss_fn="cross_entropy")
        op_f = await tc.optim_step_async(types.AdamParams(learning_rate=lr_now, beta1=0.9, beta2=0.95, eps=1e-8))
        pending.append((si, fb_f, op_f, sum(n for _, n in bd)))
        if len(pending) >= 2:
            await finish()
    while pending:
        await finish()
    return n_steps, (statistics.mean(losses) if losses else None), time.time() - t0


async def train_epochs(svc, out: Path, tag: str, datums, *, epochs, batch, lr, rank, seed, dry, init_state=None, lr_floor=0.25):
    """LoRA SFT with per-epoch Tinker state so a shutdown or a provider error costs at most one epoch.
    datums is a list of (Datum, n_target_tokens)."""
    st_path = out / f"{tag}_train_state.json"
    st = jread(st_path, {"epoch_done": 0, "state_path": None})
    if dry:
        log(f"[{tag}] dry-run: skipping {epochs} epochs on {len(datums)} datums"); return None

    async def client():
        if st["epoch_done"] and st["state_path"]:
            log(f"[{tag}] resuming after epoch {st['epoch_done']} from {st['state_path']}")
            return await resolve(svc.create_training_client_from_state_with_optimizer_async(st["state_path"]))
        if init_state:  # continue from another run's weights with a fresh optimizer
            log(f"[{tag}] starting from weights {init_state}")
            return await resolve(svc.create_training_client_from_state_async(init_state))
        return await resolve(svc.create_lora_training_client_async(base_model=FREE_MINI, rank=rank))

    tc = await client()
    ep, fails = st["epoch_done"] + 1, 0
    while ep <= epochs:
        idxs = list(range(len(datums))); random.Random(seed * 100 + ep).shuffle(idxs)
        lr_now = lr * max(lr_floor, 1.0 - (ep - 1) / max(epochs, 1))
        try:
            n_steps, mean_loss, secs = await run_epoch(tc, datums, idxs, batch, lr_now, tag, ep)
            s = await resolve(tc.save_state_async(name=f"{out.name}-{tag}-state", overwrite=True))
        except Exception as e:
            msg = str(e).lower(); fails += 1
            if fails >= 4 or any(k in msg for k in ("unauthor", "forbidden", "401", "403", "billing")):
                raise
            log(f"[{tag}] epoch {ep} failed ({str(e)[:200]}); retry {fails} from the last saved state")
            await asyncio.sleep(20 * fails)
            tc = await client()
            continue
        st = {"epoch_done": ep, "state_path": s.path}
        jwrite(st_path, st)
        log(f"[{tag} ep {ep}/{epochs}] n={len(datums)} steps={n_steps} lr={lr_now:.2e} secs={secs:.0f}" + (f" loss/tok~{mean_loss:.3f}" if mean_loss else ""))
        ep += 1
    ck = await resolve(tc.save_weights_for_sampler_async(name=f"{out.name}-{tag}"))
    return ck.path


def summarize(res: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in res:
        groups["all"].append(r)
        groups["my_voice" if r["voice"] == "me" else r["format"]].append(r)
    summ = {}
    for g, sub in groups.items():
        n = len(sub)
        pct = lambda f: round(100.0 * sum(1 for r in sub if f(r)) / n, 1)
        s = {"n": n,
             "mean_p_human_pct": round(100.0 * sum(r["p_human"] for r in sub) / n, 1),
             "pass_0.5_pct": pct(lambda r: r["p_human"] >= 0.5),
             "gate_ok_pct": pct(lambda r: r["gate_ok"]),
             "faithful_pct": pct(lambda r: r["faithful"]),
             "logic_ok_pct": pct(lambda r: r["logic_ok"] is True),
             "copied_pct": pct(lambda r: r.get("copied", False)),
             "antithesis_free_pct": pct(lambda r: not any(v.startswith("antithesis:") for v in r["violations"])),
             "crutch_free_pct": pct(lambda r: not any(v.startswith(("copywriter:", "ai_crutch:")) for v in r["violations"])),
             "avg_chars": round(sum(len(r["draft"]) for r in sub) / n, 1)}
        comp = 0.6 * s["mean_p_human_pct"] + 0.4 * s["gate_ok_pct"]
        if s["antithesis_free_pct"] < 93 or s["crutch_free_pct"] < 93:
            comp -= 50
        s["composite"] = round(comp, 2)
        summ[g] = s
    return summ


async def gen_eval(sampler, base_sampler, renderer, rows, path: Path, *, concurrency=8, temperature=0.72):
    """Tinker only: one draft per held-out spark, gated and logic-checked. Detector scores are added by score_eval."""
    if path.exists():
        return
    sem = asyncio.Semaphore(concurrency)

    async def one(r):
        async with sem:
            outs = await write_drafts(sampler, renderer, r, 1, temperature)
            d = (outs[0] if outs else "").strip()
            sc, viols = gate(r["format"], r["voice"], d, r["prompt"])
            lo = await check_logic_faithful(base_sampler, renderer, r["prompt"], d) if d else False
            return {"id": r["id"], "format": r["format"], "voice": r["voice"], "spark": r["spark"], "draft": d,
                    "human_reference": r["target"], "gate_score": sc, "gate_ok": gate_ok(r["format"], r["voice"], sc),
                    "violations": viols, "faithful": spark_faithfulness_ok(r["spark"], d), "logic_ok": lo}

    res = await asyncio.gather(*[one(r) for r in rows])
    jwrite(path, res)
    log(f"[eval drafts] {path.name}: {len(res)} drafts, {sum(1 for r in res if not r['draft'])} empty")


def score_eval(drafts_path: Path, out_path: Path, ens, meta: dict) -> dict:
    if not out_path.exists():
        res = jread(drafts_path)
        for r in res:
            r["draft"] = normalize(r["draft"])
            pr = make_prompt_text(r["format"], r["spark"], r["voice"])
            r["gate_score"], r["violations"] = gate(r["format"], r["voice"], r["draft"], pr)
            r["gate_ok"] = gate_ok(r["format"], r["voice"], r["gate_score"])
            r["copied"] = is_copy(r["draft"], r["human_reference"]) and r["format"] != "question"
        for r, p in zip(res, ens.predict_p_human([r["draft"] or " " for r in res])):
            r["p_human"] = p
        summ = summarize(res)
        jwrite(out_path, {**meta, "detector": ens.dirs, "summary": summ, "results": res})
        log(f"[eval {meta.get('stage')}] {json.dumps({k: (v['mean_p_human_pct'], v['gate_ok_pct']) for k, v in summ.items()})}")
    return jread(out_path)["summary"]


async def dump_negatives(base_sampler, sft_sampler, renderer, rows, out: Path, rng):
    """Detector round 2 (Posel's v4 -> v5 move): teach it what the base model and our own SFT writer sound like."""
    p = out / "negatives.jsonl"
    if p.exists():
        return
    picks = stratified(rows, {"tweet": 110, "reply": 110, "question": 110, "email": 100, "essay": 56, "story": 36, "paragraph": 22}, rng)
    picks += with_voice(rows, {"reply": 16, "email": 12, "question": 10, "essay": 6}, rng)
    sem = asyncio.Semaphore(8)

    async def one(r):
        async with sem:
            k = 3 if r["format"] == "paragraph" else 1
            b = await write_drafts(base_sampler, renderer, r, k, 0.8)
            s = await write_drafts(sft_sampler, renderer, r, k, 0.76)
        fmt = r["format"]
        return ([{"text": d, "label": 0, "source": "ai_inkling_base", "format": fmt, "group": r["id"]} for d in b if len(d) >= 12] +
                [{"text": d, "label": 0, "source": "ai_writer_sft", "format": fmt, "group": r["id"]} for d in s if len(d) >= 12])

    rows_out = [x for chunk in await asyncio.gather(*[one(r) for r in picks]) for x in chunk]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_out) + "\n")
    log(f"[negatives] wrote {len(rows_out)} drafts for detector round 2")


async def mine_rest(sft_sampler, base_sampler, renderer, rows, ens, thr: dict, out: Path, *, n_samples, temperature,
                    n_for=None, temp_for=None, cache_name="mine_pools.jsonl", keep_scored=None):
    """n_for / temp_for: per-format overrides of the draft count and temperature. keep_scored: a list that receives
    every clean draft with its score, for refitting the grader later."""
    cache_p = out / cache_name
    cache = {}
    if cache_p.exists():
        for l in cache_p.read_text().splitlines():
            if l.strip():
                o = json.loads(l); cache[o["id"]] = o["drafts"]
    log(f"[mine] {len(rows)} sparks, {len(cache)} already sampled")
    gen_sem = asyncio.Semaphore(8); logic_sem = asyncio.Semaphore(10); lock = asyncio.Lock()
    stats = {"sparks": len(rows), "drafts": 0, "copies_rejected": 0, "clean_faithful": 0, "detector_pass": 0, "logic_rejected": 0}

    async def pool(r):
        if r["id"] in cache:
            outs = cache[r["id"]]
        else:
            async with gen_sem:
                n = (n_for or {}).get(r["format"]) or (max(3, n_samples // 2) if r["format"] in ("essay", "story") else n_samples)
                outs = await write_drafts(sft_sampler, renderer, r, n, (temp_for or {}).get(r["format"], temperature))
            async with lock:
                with cache_p.open("a") as f:
                    f.write(json.dumps({"id": r["id"], "drafts": outs}, ensure_ascii=False) + "\n")
        seen, clean = set(), []
        for d in outs:
            stats["drafts"] += 1
            d = normalize(d); norm = " ".join(d.lower().split())
            if not d or norm in seen or norm == " ".join(r["target"].lower().split()):
                continue
            if r["format"] != "question" and is_copy(d, r["target"]):  # memorised training text is not a new winner
                stats["copies_rejected"] += 1; continue
            sc, _ = gate(r["format"], r["voice"], d, r["prompt"])
            if gate_ok(r["format"], r["voice"], sc) and spark_faithfulness_ok(r["spark"], d):
                seen.add(norm); clean.append(d); stats["clean_faithful"] += 1
        return r, clean

    pools = await asyncio.gather(*[pool(r) for r in rows])
    flat = [d for _, cl in pools for d in cl]
    ph = ens.predict_p_human(flat) if flat else []
    i = 0; scored = []
    for r, cl in pools:
        items = []
        for d in cl:
            p = ph[i]; i += 1
            if keep_scored is not None:
                keep_scored.append({"id": r["id"], "format": r["format"], "voice": r["voice"], "text": d, "p_human": p})
            if p >= thr.get(r["format"], 0.55):
                stats["detector_pass"] += 1; items.append((p, d))
        items.sort(key=lambda x: -x[0])
        if items:
            scored.append((r, items[:3]))

    async def pick(r, items):
        for p, d in items:
            async with logic_sem:
                ok = await check_logic_faithful(base_sampler, renderer, r["prompt"], d)
            if ok:
                return {"id": r["id"] + "_rest", "format": r["format"], "voice": r["voice"], "spark": r["spark"],
                        "prompt": r["prompt"], "target": d, "p_human": p}
            stats["logic_rejected"] += 1
        return None

    winners = [w for w in await asyncio.gather(*[pick(r, it) for r, it in scored]) if w]
    stats["winners"] = len(winners)
    stats["winners_by_format"] = {f: sum(1 for w in winners if w["format"] == f) for f in FORMATS}
    stats["winners_my_voice"] = sum(1 for w in winners if w["voice"] == "me")
    stats["mean_winner_p_human"] = round(sum(w["p_human"] for w in winners) / max(len(winners), 1), 3)
    return winners, stats


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="humanwriter_v1")
    ap.add_argument("--stage", choices=["all", "sft", "rest"], default="all")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--sft-lr", type=float, default=9e-5)
    ap.add_argument("--sft-batch", type=int, default=16)
    ap.add_argument("--voice-weight", type=int, default=None, help="repeat each of your own samples this many times (default: voice.json weight, 3)")
    ap.add_argument("--rest-samples", type=int, default=8)
    ap.add_argument("--rest-temp", type=float, default=0.76)
    ap.add_argument("--min-p", type=float, default=0.55)
    ap.add_argument("--joint-epochs", type=int, default=3)
    ap.add_argument("--joint-batch", type=int, default=24)
    ap.add_argument("--joint-lr", type=float, default=9e-5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true", help="no Tinker, fake sampler + fake detector, tiny subset")
    a = ap.parse_args()

    out = ROOT / "runs" / (a.run + ("_dry" if a.dry_run else ""))
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    train_all = load_jsonl(DATA / "writer_train.jsonl")
    eval_rows = load_jsonl(DATA / "writer_eval.jsonl")
    for r in train_all + eval_rows:
        r["target"] = normalize(r["target"])
    train_all = [r for r in train_all if not (r["format"] == "email" and JUNK_EMAIL.search(r["target"]))]
    gold_rows = gold_filter(train_all)
    eval_rows = eval_rows + with_voice(eval_rows, {"reply": 4, "email": 2, "question": 2, "essay": 2}, random.Random(9))
    if a.dry_run:
        gold_rows = stratified(gold_rows, {f: 6 for f in FORMATS}, rng); eval_rows = stratified(eval_rows, {f: 2 for f in FORMATS}, rng)
    n_me = sum(1 for r in gold_rows if r["voice"] == "me")
    vw = a.voice_weight or (VOICE["weight"] if VOICE else 1)
    by_f = {f: sum(1 for r in gold_rows if r["format"] == f) for f in FORMATS}
    log(f"gold rows after gate filter: {len(gold_rows)} of {len(train_all)} {by_f}; eval {len(eval_rows)}")

    renderer = make_renderer()
    gold = []
    for r in gold_rows:
        gold.extend([sft_pair(renderer, r)] * (vw if r["voice"] == "me" else 1))
    log(f"gold datums: {len(gold)}; your own samples {n_me} x{vw} = {100 * n_me * vw / max(len(gold), 1):.1f}% of the data")

    ens = None
    if a.dry_run:
        svc = None; base_sampler = FakeSampler(train_all + eval_rows); ens = FakeDetector()
    else:
        import tinker
        load_env()
        svc = tinker.ServiceClient()
        base_sampler = await resolve(svc.create_sampling_client_async(base_model=FREE_MINI))

    async def sampler_for(path):
        return base_sampler if a.dry_run else await resolve(svc.create_sampling_client_async(model_path=path))

    results = jread(out / "summary.json", {"run": a.run, "base_model": FREE_MINI})
    jwrite(out / "config.json", {**vars(a), "gold_rows": len(gold_rows), "gold_datums": len(gold), "by_format": by_f})

    # ---------------- Stage 1 (Tinker only; the detector is not loaded here)
    sft_path = results.get("sft_path")
    if not sft_path:
        log("Stage 1: SFT on real human writing")
        sft_path = await train_epochs(svc, out, "sft", gold, epochs=a.sft_epochs, batch=a.sft_batch, lr=a.sft_lr, rank=a.rank, seed=a.seed, dry=a.dry_run) or "dry"
        results["sft_path"] = sft_path; jwrite(out / "summary.json", results)
        log(f"saved {sft_path}")
    sft_sampler = await sampler_for(sft_path)
    await gen_eval(sft_sampler, base_sampler, renderer, eval_rows, out / "eval-sft-drafts.json")
    await dump_negatives(base_sampler, sft_sampler, renderer, gold_rows, out, random.Random(a.seed + 1))
    await gen_eval(base_sampler, base_sampler, renderer, eval_rows, out / "eval-base-drafts.json")
    if a.stage == "sft":
        log("stage sft done (next: fit the detector on negatives.jsonl, then --stage rest)"); return

    # ---------------- Stage 2 (detector loaded once, here)
    if ens is None:
        from detector import load_detector
        ens = load_detector()
        log(f"detector: {ens.dirs}")
    score_eval(out / "eval-base-drafts.json", out / "eval-base.json", ens, {"stage": "base"})
    results["sft_summary"] = score_eval(out / "eval-sft-drafts.json", out / "eval-sft.json", ens, {"stage": "sft", "model": sft_path})

    if not (out / "rest_winners.json").exists():
        thr, calib = {}, {}
        for f in FORMATS:
            real = [r["target"] for r in gold_rows if r["format"] == f][:60]
            med = statistics.median(ens.predict_p_human(real)) if real else 0.6
            thr[f] = round(min(a.min_p, 0.85 * med), 3); calib[f] = round(med, 3)
        log(f"[mine] real-human median p_human by format {calib}; thresholds {thr}")
        mrng = random.Random(a.seed + 2)
        counts = {"tweet": 140, "reply": 110, "question": 50, "email": 40, "essay": 36, "story": 16, "paragraph": 30}
        mine_rows = stratified(gold_rows, counts, mrng)
        mine_rows += with_voice(gold_rows, {"reply": 26, "email": 14, "question": 10, "essay": 10}, mrng)
        mine_rows += with_voice(gold_rows, {"reply": 30, "essay": 20}, mrng, as_me_par)
        t0 = time.time()
        winners, stats = await mine_rest(sft_sampler, base_sampler, renderer, mine_rows, ens, thr, out, n_samples=a.rest_samples, temperature=a.rest_temp)
        stats.update({"secs": round(time.time() - t0), "thresholds": thr, "real_human_median": calib, "detector": ens.dirs})
        jwrite(out / "rest_winners.json", {"stats": stats, "winners": winners})
        log(f"[ReST mining] {json.dumps(stats)}")
    rw = jread(out / "rest_winners.json")
    winners = rw["winners"]; results["rest_stats"] = rw["stats"]

    if len(winners) < (3 if a.dry_run else 25):
        log("too few ReST winners; keeping the SFT checkpoint")
        results.update({"best": "sft", "best_path": sft_path}); jwrite(out / "summary.json", results); return

    # ---------------- Stage 3
    final_path = results.get("final_path")
    if not final_path:
        rest_d = [sft_pair(renderer, w) for w in winners]
        joint = gold + rest_d + rest_d
        log(f"Stage 3: joint SFT on {len(joint)} datums ({len(rest_d)} winners x2)")
        final_path = await train_epochs(svc, out, "rest-final", joint, epochs=a.joint_epochs, batch=a.joint_batch, lr=a.joint_lr, rank=a.rank, seed=a.seed + 7, dry=a.dry_run) or "dry"
        results["final_path"] = final_path; jwrite(out / "summary.json", results)
    await gen_eval(await sampler_for(final_path), base_sampler, renderer, eval_rows, out / "eval-final-drafts.json")
    fs = score_eval(out / "eval-final-drafts.json", out / "eval-final.json", ens, {"stage": "rest_joint", "model": final_path})
    results["final_summary"] = fs
    best_final = fs["all"]["composite"] >= results["sft_summary"]["all"]["composite"]
    results.update({"best": "rest-final" if best_final else "sft", "best_path": final_path if best_final else sft_path})
    jwrite(out / "summary.json", results)
    log(f"[DONE] best={results['best']} {results['best_path']}")


if __name__ == "__main__":
    asyncio.run(main())
