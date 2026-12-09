"""Shared Tinker plumbing: env loading, renderer, datum building, sampling with retries, logic gate."""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import tinker
import torch
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer

from voice_config import VOICE, make_prompt_text, voice_system_block  # noqa: F401 (re-exported)

ROOT = Path(__file__).resolve().parent
FREE_MINI = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
FAMILY = FREE_MINI.split(":")[0]

# One system prompt for every format. The tweet rules are Posel's v5 hard rules. If voice.json exists, one sentence
# describing your own voice is added. Training and generation must use the same prompt, so keep voice.json unchanged.
SYSTEM = (
    "You write like a real person, never like an AI assistant, a marketer, or a LinkedIn post. "
    "The user gives a Format, sometimes a Voice, and a short rough Spark. Write that piece. "
    "Formats: tweet (one post on X), reply (a short direct answer to the question in the spark), "
    "question (one brief question a person would actually ask), email (a short plain email body), "
    "paragraph (one paragraph), essay (a few plain paragraphs), story (the opening of a short story). "
    "Stay faithful to the point and facts in the spark without inventing numbers, models, URLs, or @handles. "
    + voice_system_block() +
    "Hard rules: no 'not X, it's Y' antithesis, no 'The #1 reason...', 'What if you...', 'Why? Because...', "
    "'Here's how...', 'Fix:', em-dashes, hashtags, markdown, or sign-off offers to help. Output only the piece."
)

# Untuned Inkling thinks for ~300 tokens before it writes, even at effort 0. Without this headroom the draft is cut off
# inside the thinking block. The tuned writer skips thinking, and the stop token still ends its piece on time.
THINK_BUDGET = 700
MAX_TOKENS = {"tweet": 240, "question": 90, "reply": 420, "email": 340, "paragraph": 520, "essay": 950, "story": 850}


LOGIC_CHECK_SYSTEM = (
    "You are a strict editor checking whether a draft makes complete logical sense and is faithful to the input. "
    "The input names a Format and a rough Spark. If the spark is a question and the format is reply, the draft must be a "
    "sensible on-topic answer. If the format is question, the draft must be a sensible question about the spark. "
    "Otherwise the draft must reflect the point of the spark. Reject ANY draft with non-sequiturs, broken cause-and-effect, "
    "contradictions, topic drift, facts that contradict the spark, or garbled phrasing. "
    'Return ONLY strict JSON: {"makes_sense": true/false, "faithful": true/false}.'
)

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "just", "into", "your", "they", "them",
    "about", "more", "than", "when", "what", "will", "been", "were", "their", "there", "here", "only",
    "some", "like", "very", "also", "over", "most", "much", "even", "still", "make", "really", "actually",
    "spark", "quote", "tweeting", "rough", "note", "people", "things", "thing", "good", "best", "dont", "cant",
}


def load_env() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    for p in (ROOT / ".env", Path.home() / ".tinker" / ".env", Path.home() / ".config" / "tinker" / ".env"):
        if p.exists():
            for ln in p.read_text().splitlines():
                ln = ln.strip()
                if ln.startswith("TINKER_API_KEY="):
                    os.environ["TINKER_API_KEY"] = ln.split("=", 1)[1].strip().strip('"').strip("'")
                    return


def make_renderer():
    tok = get_tokenizer(FAMILY)
    name = model_info.get_recommended_renderer_names(FAMILY)[0]
    return renderers.get_renderer(name, tok, model_name=FAMILY)


def build_sft_datum(renderer, prompt_text: str, target_text: str) -> types.Datum:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt_text},
        {"role": "assistant", "content": target_text},
    ]
    model_input, weights = renderer.build_supervised_example(msgs, effort=0.0)
    if not isinstance(weights, torch.Tensor):
        weights = torch.tensor(weights, dtype=torch.float32)
    return datum_from_model_input_weights(model_input, weights)


def build_prompt(renderer, prompt_text: str) -> types.ModelInput:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt_text}]
    return renderer.build_generation_prompt(msgs, effort=0.0)


def clean_output(parsed) -> str:
    """Text part only. If parsing failed (cut off mid-message) keep whatever came after the thinking block, else ''."""
    t = renderers.get_text_content(parsed).strip()
    if "<|content_thinking|>" in t or t.startswith("<|message_model|>"):
        if "<|content_text|>" not in t:
            return ""
        t = re.sub(r"<\|[a-z_]+\|>", "", t.split("<|content_text|>")[-1]).strip()
    return t


async def resolve(value: Any) -> Any:
    while True:
        if inspect.isawaitable(value):
            value = await value
        elif hasattr(value, "result_async"):
            value = await value.result_async()
        else:
            return value


async def sample_chat(sampler, renderer, system: str, user: str, n: int, max_tokens: int, temperature: float,
                      retries: int = 6) -> list[str]:
    """n completions for (system, user). Returns [] if the provider keeps failing; auth errors raise."""
    if hasattr(sampler, "fake"):
        return sampler.fake(system, user, n)
    prompt = renderer.build_generation_prompt(
        [{"role": "system", "content": system}, {"role": "user", "content": user}], effort=0.0)
    params = types.SamplingParams(max_tokens=max_tokens + THINK_BUDGET, temperature=temperature,
                                  stop=renderer.get_stop_sequences())
    delay = 2.0
    for attempt in range(retries):
        try:
            resp = await resolve(sampler.sample_async(prompt=prompt, num_samples=n, sampling_params=params))
            out = []
            for seq in resp.sequences:
                try:
                    parsed, _ = renderer.parse_response(seq.tokens)
                    out.append(clean_output(parsed))
                except Exception:
                    out.append("")
            return out
        except Exception as e:
            msg = str(e).lower()
            if any(k in msg for k in ("unauthor", "forbidden", "invalid api key", "401", "403", "billing", "payment")):
                raise
            if attempt == retries - 1:
                print(f"[sample_chat] giving up after {retries} tries: {str(e)[:200]}", flush=True)
                return []
            await asyncio.sleep(delay + random.random())
            delay = min(delay * 2, 40)
    return []


async def write_drafts(sampler, renderer, row: dict, n: int, temperature: float) -> list[str]:
    return await sample_chat(sampler, renderer, SYSTEM, row["prompt"], n, MAX_TOKENS.get(row["format"], 400), temperature)


def extract_json_object(s: str) -> dict | None:
    m = re.search(r"\{.*?\}", s, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


async def check_logic_faithful(base_sampler, renderer, spark_prompt: str, draft: str) -> bool:
    """Base model as judge at temperature 0. Long drafts need more room: with the old 640 token cap the judge's answer
    came back empty for most stories (it was still thinking), which read as a fail. An empty answer is retried once with
    more room. A story's spark is only a few content words, so a story is judged on making sense alone."""
    u = f"Input:\n{spark_prompt}\n\nDraft:\n{draft}\n\nReturn JSON."
    long_form = len(draft) > 900
    obj = {}
    for cap in ((1500, 2600) if long_form else (640, 1500)):
        outs = await sample_chat(base_sampler, renderer, LOGIC_CHECK_SYSTEM, u, 1, cap, 0.0)
        obj = extract_json_object(outs[0] if outs else "") or {}
        if obj:
            break
    if spark_prompt.startswith("Format: story"):
        return obj.get("makes_sense") is True
    return bool(obj.get("makes_sense") is True and obj.get("faithful") is True)


def spark_faithfulness_ok(spark: str, draft: str, min_cov: float = 0.33) -> bool:
    sp_toks = {w for w in re.findall(r"[a-z0-9]{3,}", spark.lower()) if w not in STOPWORDS}
    if len(sp_toks) < 3:
        return True
    dr_low = draft.lower()
    dr_toks = set(re.findall(r"[a-z0-9]{3,}", dr_low))
    hits = sum(1 for w in sp_toks if w in dr_toks or (len(w) >= 5 and w[:5] in dr_low))
    return hits / len(sp_toks) >= min_cov


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
