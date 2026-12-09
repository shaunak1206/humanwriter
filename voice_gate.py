"""Deterministic anti-AI-slop gates. No model is involved: these are regular expressions and counts.

tweet_gate():     reimplementation of Jacob Posel's voice_gate_v5 (MIT). His v3/v4 helpers were not published, so the
                  antithesis / slop / copywriter / coherence / grounding checks are rebuilt from the published v5 file,
                  its self-tests, and his methodology notes.
generic_gate():   the same idea for replies, questions, emails, paragraphs, essays and stories.
own_voice_gate(): drafts in your own voice. Same rules, plus banned_words from voice.json, minus any rule you list
                  under "allow" there. Soft flags are tolerated.

The gates are used twice: to drop human training text that happens to contain AI tells, and to reject model drafts.
"""
from __future__ import annotations

import re
from pathlib import Path

from voice_config import VOICE

# ---------------------------------------------------------------- shared helpers
ANTITHESIS_PATTERNS = [
    ("not_x_but_y", r"\bnot\s+(?:just\s+|only\s+|merely\s+|simply\s+|about\s+)?[^.!?\n]{1,60}?,?\s+but\s+(?:also\s+|rather\s+)?\w"),
    ("isnt_x_its_y", r"\b(?:is|was|are|were|it)(?:n[’']t|\s+not|[’']s\s+not)\s+(?:just\s+|only\s+|merely\s+|simply\s+|about\s+|a\s+)?[^.!?\n]{1,60}?[,;.]\s*(?:it|they|this|that)(?:[’']s|\s+is|\s+was|\s+are|\s+were)\b"),
    ("x_not_y_tail", r",\s+not\s+(?:a\s+|an\s+|the\s+)?[a-z][^.!?\n]{0,40}[.!?]?\s*$"),
    ("less_about_more_about", r"\bless\s+about\b[^.!?\n]{1,80}\bmore\s+about\b"),
    ("more_than_just", r"\bmore\s+than\s+just\b"),
    ("x_period_not_y", r"[.!?]\s+not\s+[a-z][^.!?\n]{0,40}[.!?]"),
]

BANNED_SLOP_PATTERNS = [
    ("em_dash", r"[—–]"),
    ("hashtag", r"(?:^|\s)#\w+"),
    ("game_changer", r"\bgame[- ]?changer\b"),
    ("delve", r"\bdelv(?:e|es|ing)\b"),
    ("in_todays", r"\bin\s+today[’']?s\b"),
    ("let_that_sink_in", r"\blet\s+that\s+sink\s+in\b"),
    ("heres_the_thing", r"\bhere[’']?s\s+the\s+thing\b"),
    ("buckle_up", r"\bbuckle\s+up\b"),
    ("the_future_is", r"\bthe\s+future\s+(?:is|of\s+\w+\s+is)\s+here\b"),
    ("unlock", r"\bunlock(?:s|ing|ed)?\b"),
    ("leverage", r"\bleverag(?:e|es|ing)\b"),
    ("seamless", r"\bseamless(?:ly)?\b"),
    ("testament", r"\ba\s+testament\s+to\b"),
    ("genuinely", r"\bgenuinely\b"),
    ("deep_dive", r"\bdeep[- ]dive\b"),
    ("robot_emoji_spam", r"(?:[\U0001F300-\U0001FAFF]\s*){3,}"),
    ("ai_closer_the_rest_is", r"\bthe\s+rest\s+is\s+(?:just\s+)?(?:noise|details|execution)\b"),
    ("thats_the_whole", r"\bthat[’']?s\s+the\s+(?:whole\s+)?(?:point|game|job|story)\.?\s*$"),
]

COPYWRITER_PATTERNS = [
    ("number_one_reason", r"\bthe\s+#?\s?1\s+(?:reason|mistake|thing|skill)\b|\bthe\s+number\s+one\s+(?:reason|mistake)\b"),
    ("what_if_you", r"(?:^|\n|[.!?]\s+)what\s+if\s+(?:you|we|i)\b"),
    ("heres_how", r"\bhere[’']?s\s+how\b"),
    ("imagine_if", r"(?:^|\n|[.!?]\s+)imagine\s+(?:if|a|this)\b"),
    ("stop_doing", r"(?:^|\n)\s*stop\s+(?:doing|using|building|writing)\b"),
    ("the_secret", r"\bthe\s+secret\s+(?:to|is|that)\b"),
    ("nobody_talks_about", r"\bnobody\s+(?:talks|is\s+talking)\s+about\b"),
    ("most_people_dont", r"\bmost\s+people\s+(?:don[’']?t|do\s+not|won[’']?t|never)\b"),
    ("hot_take", r"(?:^|\n)\s*(?:hot\s+take|unpopular\s+opinion|controversial\s+take)\s*[:\-]"),
    ("thread_marker", r"(?:^|\n)\s*(?:a\s+)?thread\s*(?:🧵|\(1/|\d+/)|🧵"),
    ("numbered_list_tweet", r"(?:^|\n)\s*1[.)]\s.+\n\s*2[.)]\s"),
    ("bookmark_this", r"\b(?:bookmark|save)\s+this\b"),
    ("this_changes_everything", r"\bthis\s+changes\s+everything\b"),
    ("in_a_world_where", r"\bin\s+a\s+world\s+where\b"),
    ("your_move", r"\byour\s+move\.?\s*$"),
]

V5_AI_CRUTCH_PATTERNS = [
    ("why_because_qa", r"(?:^|\n)\s*why\?\s+because\b"),
    ("heres_how_to_do_it", r"\bhere(?:'s|’s| is)\s+how\s+to\s+do\s+it\b"),
    ("label_colon_line", r"(?:^|\n)\s*(?:fix|result|verdict|moral|lesson|tl;?dr|takeaway|bottom\s+line)\s*:\s"),
    ("thats_it_closer", r"\bthat(?:'s|’s)\s+it\.\s*that(?:'s|’s)\s+the\b"),
    ("still_underrated_closer", r"\bis\s+still\s+underrated\.?\s*$"),
    ("not_a_closer", r"\bis\s+a\s+[a-z -]{2,24},\s*not\s+a\s+[a-z -]{2,24}\.?\s*$"),
    ("swarm_of_multi_agents", r"\bswarm\s+of\s+multi[- ]agents?\b"),
    ("double_etc", r"\betc\.?\b.*\betc\.?\b"),
    ("rhetorical_reveal", r"(?:^|[.!?]\s+)(?:the\s+(?:result|answer|catch|problem|twist|kicker)|so\s+what)\?"),
]


def has_antithesis(t: str) -> list[str]:
    return [f"antithesis:{n}" for n, p in ANTITHESIS_PATTERNS if re.search(p, t, flags=re.I | re.M)]


def coherence_violations(t: str, prompt_text: str = "", long_form: bool = False) -> list[str]:
    v = []
    words = re.findall(r"[a-z0-9']+", t.lower())
    for i in range(len(words) - 2):
        if words[i] == words[i + 1] == words[i + 2]:
            v.append("coherence:triple_word"); break
    grams = [" ".join(words[i:i + 4]) for i in range(len(words) - 3)]
    if grams and not long_form and max(grams.count(g) for g in set(grams)) >= 2 and len(words) < 140:
        v.append("coherence:repeated_4gram")
    if grams and long_form:
        from collections import Counter
        top = Counter(grams).most_common(1)[0][1]
        if top >= max(4, len(words) // 60):
            v.append("coherence:repeated_4gram")
    if re.search(r"\bis\s+the\s+\w+\s+is\s+the\s+\w+\s+is\s+the\b", t, flags=re.I):
        v.append("coherence:is_the_chain")
    if re.search(r"(.)\1{5,}", t):
        v.append("coherence:char_run")
    floor = 0.45 if len(words) < 90 else (0.33 if len(words) < 220 else 0.24)
    if len(words) >= 12 and len(set(words)) / len(words) < floor:
        v.append("coherence:low_lexical_diversity")
    return v


def _nums(s: str) -> set[str]:
    return {re.sub(r"[,]", "", n) for n in re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?[xX]?", s)}


def factual_grounding_violations(prompt_text: str, draft: str, numbers: bool = True) -> list[str]:
    v = []
    p = prompt_text.lower()
    pn = _nums(p)
    if not numbers:
        for h in set(re.findall(r"@\w{2,}", draft)):
            if h.lower() not in p:
                v.append(f"invented_handle:{h}"); break
        for u in set(re.findall(r"https?://\S+", draft, flags=re.I)):
            if u.lower() not in p:
                v.append(f"invented_url:{u}"); break
        return v
    for n in _nums(draft):
        core = n.strip("$%xX")
        if not core:
            continue
        if n not in pn and core not in {c.strip("$%xX") for c in pn} and not re.fullmatch(r"[12]", core):
            v.append(f"invented_number:{n}"); break
    for h in set(re.findall(r"@\w{2,}", draft)):
        if h.lower() not in p:
            v.append(f"invented_handle:{h}"); break
    for u in set(re.findall(r"https?://\S+|\b\w+\.(?:com|ai|io|org|net|me)\b", draft, flags=re.I)):
        if u.lower() not in p:
            v.append(f"invented_url:{u}"); break
    for m in set(re.findall(r"\b\d+(?:\.\d+)?x\b", draft, flags=re.I)):
        if m.lower() not in p:
            v.append(f"invented_multiplier:{m}"); break
    for d in set(re.findall(r"\b\d+\s+(?:hours?|days?|weeks?|months?|years?|minutes?|mins?)\b", draft, flags=re.I)):
        if d.lower() not in p and not any(tok in p for tok in d.lower().split()[:1]):
            v.append(f"invented_duration:{d}"); break
    return v


def _crutch_violations(draft: str) -> list[str]:
    viols = []
    for name, pat in COPYWRITER_PATTERNS:
        if re.search(pat, draft, flags=re.I | re.M):
            viols.append(f"copywriter:{name}")
    for name, pat in V5_AI_CRUTCH_PATTERNS:
        if re.search(pat, draft, flags=re.I | re.M | re.S):
            viols.append(f"ai_crutch:{name}")
    return viols


HARD_PREFIXES = ("antithesis:", "copywriter:", "ai_crutch:", "slop:", "coherence:", "invented_")


def tweet_gate(draft: str, prompt_text: str = "") -> tuple[float, list[str]]:
    """Return (score in {0.0, 0.5, 1.0}, violations). Mirrors voice_gate_v5."""
    t = draft.strip()
    viols: list[str] = []
    if len(t) < 35:
        viols.append("too_short")
    if len(t) > 650:
        viols.append("too_long")
    if t.startswith('"') and t.endswith('"') and t.count('"') == 2:
        viols.append("wrapped_in_quotes")
    viols.extend(has_antithesis(t))
    viols.extend(_crutch_violations(t))
    for name, pat in BANNED_SLOP_PATTERNS:
        if re.search(pat, t, flags=re.I):
            viols.append(f"slop:{name}")
    viols.extend(coherence_violations(t, prompt_text))
    viols.extend(factual_grounding_violations(prompt_text, t))
    if len(t) > 360 and "\n" not in t:
        viols.append("wall_of_text")
    if not viols:
        return 1.0, []
    hard = any(v.startswith(HARD_PREFIXES) or v in ("too_short", "wrapped_in_quotes") for v in viols)
    return (0.0 if hard else 0.5), viols


ASSISTANT_PATTERNS = [
    ("as_an_ai", r"\bas\s+an\s+ai\b|\blanguage\s+model\b"),
    ("hope_this_helps", r"\bi\s+hope\s+this\s+helps\b|\blet\s+me\s+know\s+if\s+you\s+(?:have|need|want)\b.*$"),
    ("sure_opener", r"^\s*(?:sure|certainly|absolutely|of\s+course|great\s+question)[!,.]"),
    ("here_is_opener", r"^\s*here(?:'s|’s|\s+is|\s+are)\s+(?:a|an|the|my|your|some)\b"),
    ("markdown", r"\*\*[^*\n]+\*\*|(?:^|\n)#{1,4}\s|(?:^|\n)\s*[-*•]\s+\S.*\n\s*[-*•]\s+\S"),
    ("in_conclusion", r"(?:^|\n|[.!?]\s+)(?:in\s+conclusion|in\s+summary|to\s+sum\s+up|overall),"),
    ("format_echo", r"^\s*(?:format|spark|voice|tweet|reply|essay|email|subject)\s*:"),
    ("its_important_to", r"\bit(?:'s|’s|\s+is)\s+(?:important|worth)\s+(?:to\s+note|noting|to\s+remember)\b"),
]


def assistant_violations(t: str) -> list[str]:
    return [f"ai_crutch:{n}" for n, p in ASSISTANT_PATTERNS if re.search(p, t, flags=re.I | re.M)]


LENGTHS = {"tweet": (35, 650), "question": (12, 240), "reply": (60, 1500), "email": (40, 1300),
           "paragraph": (120, 1800), "essay": (500, 4800), "story": (300, 4200)}


def generic_gate(fmt: str, draft: str, prompt_text: str = "") -> tuple[float, list[str]]:
    """Anti-slop gate for non-tweet formats in the generic human voice."""
    t = draft.strip()
    lo, hi = LENGTHS.get(fmt, (40, 4800))
    viols: list[str] = []
    if len(t) < lo:
        viols.append("too_short")
    if len(t) > hi:
        viols.append("too_long")
    if fmt == "question" and "?" not in t:
        viols.append("coherence:not_a_question")
    viols.extend(assistant_violations(t))
    viols.extend(has_antithesis(t))
    viols.extend(_crutch_violations(t))
    for name, pat in BANNED_SLOP_PATTERNS:
        if re.search(pat, t, flags=re.I):
            viols.append(f"slop:{name}")
    viols.extend(coherence_violations(t, prompt_text, long_form=fmt in ("essay", "story", "reply", "email", "paragraph")))
    viols.extend(factual_grounding_violations(prompt_text, t, numbers=False))
    if not viols:
        return 1.0, []
    hard = any(v.startswith(HARD_PREFIXES) or v == "too_short" for v in viols)
    return (0.0 if hard else 0.5), viols


def own_voice_gate(fmt: str, draft: str, prompt_text: str = "") -> tuple[float, list[str]]:
    """Drafts in your own voice (voice.json). The usual rules, plus your banned_words, minus the rules you allow."""
    sc, viols = tweet_gate(draft, prompt_text) if fmt == "tweet" else generic_gate(fmt, draft, prompt_text)
    v = VOICE or {}
    low = draft.lower()
    for w in v.get("banned_words", []):
        if re.search(r"\b" + re.escape(w) + r"\b", low):
            viols.append(f"slop:word:{w}")
    allow = set(v.get("allow", []))
    viols = [x for x in viols if x.split(":")[-1] not in allow]
    if not viols:
        return 1.0, []
    hard = any(x.startswith(HARD_PREFIXES) or x in ("too_short", "wrapped_in_quotes") for x in viols)
    return (0.0 if hard else 0.5), viols


_FOREIGN = re.compile(r"[\u0370-\u1FFF\u2E80-\uA7FF\uAC00-\uD7AF]")


def _unfinished_lines(draft: str) -> int:
    """Paragraphs that stop mid-sentence before the piece is over ("I think my" then a blank line). The small model does
    this at higher temperatures. The last line is exempt because the token limit can cut it, and short lines are exempt
    because they may be headings."""
    lines = [ln.strip() for ln in draft.split("\n") if ln.strip()]
    return sum(1 for ln in lines[:-1] if len(ln.split()) >= 7 and ln[-1] not in ".!?\"')]:;*\u201d\u2019")


def gate(fmt: str, voice: str, draft: str, prompt_text: str = "", *, check_lines: bool = True) -> tuple[float, list[str]]:
    """Dispatch: your own voice -> own_voice_gate, tweets -> Posel's gate, everything else -> generic gate."""
    if _FOREIGN.search(draft) or "<|" in draft:  # stray non-Latin tokens or leaked control tokens from the small model
        return 0.0, ["slop:garbled_token"]
    if check_lines and fmt in ("essay", "story", "paragraph", "reply") and _unfinished_lines(draft):
        return 0.0, ["coherence:unfinished_paragraph"]
    if voice == "me":
        return own_voice_gate(fmt, draft, prompt_text)
    if fmt == "tweet":
        return tweet_gate(draft, prompt_text)
    return generic_gate(fmt, draft, prompt_text)


def gate_ok(fmt: str, voice: str, score: float) -> bool:
    """Generic drafts must be fully clean. Your own voice tolerates soft flags."""
    return score > 0.0 if voice == "me" else score == 1.0


def _self_tests() -> None:
    bad = [
        ("Why? Because every workflow dies in a tab. Put marketing, ops, etc. with shared files, etc.", "50 seats only 3 build workflows"),
        ("After shipping a system, here's how to do it:\n1. git\n2. rules", "keep internal docs fresh"),
        ("Fix: put marketing and ops in one harness.", "shared agent harness"),
        ("One agent that can verify its own work > a swarm of multi-agents.", "1 agent with test vs 12-agent swarm"),
        ("Small model + your own data is still underrated.", "3.4B model trained on 45 screenshots"),
        ("That's it. That's the whole playbook.", "technical launch posts"),
        ("Swapping models is a config change, not a migration.", "multi-model orchestration"),
        ("It's not about the model, it's about the data you feed it.", "data matters more than model"),
        ("The #1 reason your agent fails is context — fix that first", "agents fail on context"),
        ("We saw a 10x speedup and 40% fewer bugs after switching", "switched to typed configs"),
    ]
    for txt, pr in bad:
        sc, v = tweet_gate(txt, pr)
        assert sc == 0.0, f"FAILED to catch: {txt!r} -> {sc}, {v}"
    good = [
        ("this is the most insane advice i've ever heard\n\ni can build a 50 question eval from my own real bugs in 10 minutes", "50 example eval in 10 min vs leaderboards"),
        ("half the multi-agent demos i see are 12 agents talking to each other with zero tests. one agent with a real check beats all of them", "12 agents vs 1 agent with a basic test"),
        ("had to do it, meme was too good, periodic table live now in @GoogleAIStudio : )", "periodic table app now live in @GoogleAIStudio, inspired by a meme, couldn't resist building"),
    ]
    for txt, pr in good:
        sc, v = tweet_gate(txt, pr)
        assert sc == 1.0, f"FALSE POSITIVE: {txt!r} -> {sc}, {v}"
    ai = "This is not just a tool, it is a movement. Ultimately, leveraging AI unlocks a seamless journey. The result? Fewer bugs. " * 2
    sc, v = generic_gate("paragraph", ai, "ai tools help students")
    assert sc == 0.0, v
    # how much real human text the gate rejects, per format (needs data/writer_train.jsonl from build_corpus.py)
    data = Path(__file__).parent / "data" / "writer_train.jsonl"
    if data.exists():
        import json
        from collections import defaultdict
        rows = [json.loads(l) for l in open(data)]
        tot, fail, why = defaultdict(int), defaultdict(int), defaultdict(lambda: defaultdict(int))
        for r in rows:
            sc, v = gate(r["format"], r["voice"], r["target"], r["prompt"], check_lines=False)
            tot[r["format"]] += 1
            if not gate_ok(r["format"], r["voice"], sc):
                fail[r["format"]] += 1
                for x in v:
                    why[r["format"]][x] += 1
        for f in tot:
            top = sorted(why[f].items(), key=lambda kv: -kv[1])[:5]
            print(f"[gate] real human {f:9s} rejected {fail[f]:3d}/{tot[f]:3d}  top reasons {top}")
    print("[voice_gate self-tests OK]")


if __name__ == "__main__":
    _self_tests()
