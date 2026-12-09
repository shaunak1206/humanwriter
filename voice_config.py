"""Your own voice, read from voice.json (optional). No heavy imports, so every script can use it.

voice.json:
  {
    "name": "Alex",                      # the tag the model learns: prompts carry "Voice: Alex"
    "description": "long plain sentences, repeats the key nouns, few commas, plain last sentence",
    "weight": 3,                         # how many times each of your samples is repeated in training
    "banned_words": ["delve"],           # words you never use; a draft in your voice that has one is rejected
    "allow": ["em_dash"]                 # gate rules to switch off for your voice (you really do write that way)
  }

Without voice.json everything still works: the model learns the generic human voice only.
Do not change name or description after training. They are part of the prompt the model was trained on.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_voice() -> dict | None:
    p = ROOT / "voice.json"
    if not p.exists():
        return None
    v = json.loads(p.read_text(encoding="utf-8"))
    name = str(v.get("name", "")).strip()
    if not name:
        return None
    return {"name": name,
            "description": str(v.get("description", "")).strip().rstrip("."),
            "weight": max(1, int(v.get("weight", 3))),
            "banned_words": [str(w).lower() for w in v.get("banned_words", [])],
            "allow": [str(w) for w in v.get("allow", [])]}


VOICE = load_voice()


def voice_system_block() -> str:
    """The sentence added to the system prompt when a voice is configured."""
    if not VOICE:
        return ""
    d = VOICE["description"]
    return f"When Voice is {VOICE['name']}, write as {VOICE['name']}" + (f": {d}. " if d else ". ")


def make_prompt_text(fmt: str, spark: str, voice: str = "generic") -> str:
    """voice is "generic" or "me". "me" adds the Voice tag with your name."""
    tag = f"Voice: {VOICE['name']}\n" if voice == "me" and VOICE else ""
    return f"Format: {fmt}\n{tag}Spark: {spark}"
