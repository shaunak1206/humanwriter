#!/usr/bin/env python3
"""Step 5. Tiny live check of the whole Tinker path: base sampling, logic judge, 2 training steps, save, sample the LoRA.
All compute is on Tinker. Nothing heavy runs locally (no detector)."""
import asyncio
import random
import time

import tinker
from tinker import types

from tinker_common import (FREE_MINI, ROOT, build_sft_datum, check_logic_faithful, load_env, load_jsonl,
                           make_renderer, resolve, write_drafts)
from voice_gate import gate


async def main():
    load_env()
    t0 = time.time()
    rows = load_jsonl(ROOT / "data" / "writer_train.jsonl")
    rng = random.Random(1)
    rng.shuffle(rows)
    one_per = {}
    for r in rows:
        one_per.setdefault(r["format"], r)
    renderer = make_renderer()
    svc = tinker.ServiceClient()
    base = await resolve(svc.create_sampling_client_async(base_model=FREE_MINI))
    print(f"base sampler ready {time.time() - t0:.0f}s", flush=True)
    for f, r in one_per.items():
        t1 = time.time()
        d = (await write_drafts(base, renderer, r, 1, 0.8) or [""])[0]
        sc, viols = gate(f, r["voice"], d, r["prompt"])
        print(f"\n[{f}] {time.time() - t1:.1f}s gate={sc} {viols[:3]}\n  spark: {r['spark'][:110]}\n  base : {d[:260]!r}", flush=True)
    r = one_per["reply"]
    ok = await check_logic_faithful(base, renderer, r["prompt"], r["target"])
    bad = await check_logic_faithful(base, renderer, r["prompt"], "Bananas are purple because the moon voted for taxes in 1840.")
    print(f"\nlogic judge: real answer -> {ok} (want True), nonsense -> {bad} (want False)", flush=True)

    datums = [build_sft_datum(renderer, x["prompt"], x["target"]) for x in rows[:16]]
    print("tokens per datum:", sorted(d.model_input.length for d in datums), flush=True)
    tc = await resolve(svc.create_lora_training_client_async(base_model=FREE_MINI, rank=32))
    for i in range(2):
        t1 = time.time()
        fb = tc.forward_backward_async(datums[i * 8:(i + 1) * 8], loss_fn="cross_entropy")
        op = tc.optim_step_async(types.AdamParams(learning_rate=9e-5, beta1=0.9, beta2=0.95, eps=1e-8))
        res = await resolve(fb)
        await resolve(op)
        print(f"train step {i + 1}: {time.time() - t1:.1f}s metrics={dict(getattr(res, 'metrics', {}) or {})}", flush=True)
    ck = await resolve(tc.save_weights_for_sampler_async(name="humanwriter-smoke"))
    st = await resolve(tc.save_state_async(name="humanwriter-smoke-state", overwrite=True))
    print("sampler path:", ck.path, "\nstate path:", st.path, flush=True)
    tuned = await resolve(svc.create_sampling_client_async(model_path=ck.path))
    d = (await write_drafts(tuned, renderer, one_per["tweet"], 1, 0.76) or [""])[0]
    print(f"tuned sample: {d[:200]!r}\nSMOKE OK in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
