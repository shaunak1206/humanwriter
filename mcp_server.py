#!/usr/bin/env python3
"""Step 11. MCP server for your fine-tuned writer (stdio), for Claude Code, Codex, or any MCP client.

Tools:
  write       drafts text with the fine-tuned model on Tinker and returns the best drafts, already checked
  score_text  grades any text with the local grader (0 to 100, higher reads more human)

Every call runs generate.py in a short-lived, low-priority child process, so nothing heavy stays in memory between calls
(it was built on an 8 GB laptop). Only one call runs at a time, across every client.

Edit INSTRUCTIONS below to say when your assistant should use it. Register it with:
  claude mcp add --scope user humanwriter -- /full/path/to/run.sh
  codex mcp add humanwriter -- /full/path/to/run.sh
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import Context, MCPServer

ROOT = Path(__file__).resolve().parent
PY = str(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv" / "bin" / "python").exists() else sys.executable
DEFAULT_VOICE = "me" if (ROOT / "voice.json").exists() else "generic"
LOCK = ROOT / ".mcp.lock"
TIMEOUT_S = 900
MIN_FREE_PCT = 12          # below this much free memory, skip the local grader instead of loading it

INSTRUCTIONS = """\
humanwriter is the user's own fine-tuned writing model. It was trained on real human writing and on the user's own \
samples, so its drafts read as written by a person, and in the user's voice when asked.

When to use `write`:
- Whenever the user asks you to write, draft or rewrite text that will be sent, posted or submitted as theirs: short \
answers, application answers, replies, questions, emails, tweets and posts, paragraphs, essays, stories.
- Also, without being asked, whenever a task you are doing for them needs that kind of text (for example a short-answer \
box in a form, or a message they will send).
- Not for your own replies in the conversation, code, commit messages, documentation, or structured documents.

How:
1. Give it the context it needs, every time. The writing model knows nothing about the user, the topic or this \
conversation: it sees only `spark`. Before calling, collect what the piece needs: who it is for and why, the facts about the \
user or the topic, the points to make, and any length or wording requirement. Take them from the conversation and the user's \
files, or look them up. Put every fact, name and number into `spark`. Rough notes are fine. The model invents details it \
is not given, so anything that must be true has to be in the spark. If a needed fact about the user is not available, ask \
them or leave it out; do not guess.
   Sources: if the piece relies on outside facts, statistics, quotes or references, find the real sources first and put the \
exact facts with their source names in `spark`. Never let the model supply a citation, and give the user the sources along \
with the draft.
2. Use voice "me" for anything in the user's own voice, and "generic" for fiction or text in no particular voice.
3. Take the first draft marked usable. Check each fact, name, number and citation in it against what the user gave you. \
If it made something up, call `write` again or cut that sentence.
4. Give the user the draft with as few edits as possible. Rewriting it yourself makes it read as AI again. If you had to \
edit more than a sentence, run `score_text` on the result.
5. If the user has given you their own style rules, those still apply to the final text.

Speed: a call usually takes 30 to 60 seconds, sometimes a few minutes for essays and stories. One call runs at a time.
"""

mcp = MCPServer("humanwriter", instructions=INSTRUCTIONS, log_level="WARNING")

Format = Literal["tweet", "reply", "question", "email", "paragraph", "essay", "story"]


def _free_memory_pct() -> int | None:
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"free percentage:\s*(\d+)%", out)
        return int(m.group(1)) if m else None
    except Exception:
        return None


async def _run(args: list[str], ctx: Context | None, label: str, stdin: str | None = None) -> tuple[int, str, str]:
    """Run one child process at low priority, one at a time across every client of this server."""
    lock = open(LOCK, "w")
    waited = 0
    try:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if waited >= TIMEOUT_S:
                    return 1, "", "another humanwriter call has been running for 15 minutes; try again later"
                await asyncio.sleep(2); waited += 2
        proc = await asyncio.create_subprocess_exec(
            "nice", "-n", "19", PY, *args, cwd=str(ROOT),
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        task = asyncio.ensure_future(proc.communicate(stdin.encode() if stdin is not None else None))
        secs = 0
        while not task.done():
            await asyncio.wait([task], timeout=5)
            secs += 5
            if task.done():
                break
            if secs >= TIMEOUT_S:
                proc.kill()
                return 1, "", f"timed out after {TIMEOUT_S} s"
            if ctx is not None:
                try:
                    await ctx.report_progress(secs, TIMEOUT_S, f"{label} ({secs} s)")
                except Exception:
                    pass
        out, err = task.result()
        return proc.returncode or 0, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")
    finally:
        try:
            fcntl.flock(lock, fcntl.LOCK_UN)
        finally:
            lock.close()


def _tail(err: str, n: int = 6) -> str:
    lines = [ln for ln in err.strip().splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


@mcp.tool(structured_output=False)
async def write(format: Format, spark: str, voice: Literal["me", "generic"] = DEFAULT_VOICE, drafts: int = 3,
                check: bool = True, ctx: Context | None = None) -> str:
    """Draft text with the user's fine-tuned human-writing model. Use this for any text that will be sent, posted or
    submitted as the user's: short answers, replies, questions, emails, tweets, paragraphs, essays, stories.

    format: tweet (a post, up to about 280 characters), reply (a short answer to a question; put the question in the
      spark along with the points to make), question (one brief question about the spark), email, paragraph (one
      paragraph, about 60 to 150 words; use this for most application short answers), essay (several paragraphs, about
      150 to 400 words), story (fiction).
    spark: rough notes for the piece, and the only thing the model sees. Include the context (who it is for, the
      purpose), every fact, name and number that must appear, the point to make, and for outside facts the real source
      to cite. The model invents details and citations it is not given.
    voice: "me" writes in the user's own voice (the default when voice.json exists). "generic" is a neutral human
      voice; use it for fiction.
    drafts: how many of the best drafts to return (1 to 5).
    check: grade the drafts with the local grader and a logic check before ranking. Leave on. Turning it off is faster
      and loads nothing on the laptop, but the drafts come back unranked.

    Returns the drafts best first, each with its checks. Verify the facts in the draft you use against the spark.
    """
    spark = (spark or "").strip()
    if not spark:
        return "Error: spark is empty. Give the rough notes or the question to answer."
    drafts = max(1, min(5, int(drafts)))
    args = ["generate.py", "--format", format, "--spark", spark, "--voice", voice, "--top", str(drafts), "--json"]
    note = ""
    if not check:
        args += ["--no-score", "--no-logic"]
    else:
        free = _free_memory_pct()
        if free is not None and free < MIN_FREE_PCT:
            args += ["--no-score"]
            note = f"Note: only {free}% of memory was free, so the local grader was skipped. Drafts are ranked by the style and logic checks only.\n\n"
    code, out, err = await _run(args, ctx, f"writing {format}")
    if code != 0:
        return f"Error: the writer failed.\n{_tail(err)}"
    try:
        rows = json.loads(out[out.index("["):])
    except Exception:
        return f"Error: could not read the writer's output.\n{_tail(err) or out[-400:]}"
    if not rows:
        return "No drafts came back. Call write again."
    parts = []
    usable_n = 0
    for i, r in enumerate(rows, 1):
        clean = bool(r.get("gate_ok")) and bool(r.get("faithful"))
        usable = clean and r.get("logic_ok") is not False
        usable_n += usable
        ph = "not graded" if r.get("p_human") is None else f"{100 * r['p_human']:.0f}/100"
        logic = {True: "pass", False: "FAIL", None: "not checked"}[r.get("logic_ok")]
        style = "pass" if r.get("gate_ok") else "FAIL (" + ", ".join((r.get("violations") or [])[:4]) + ")"
        words = len(r["draft"].split())
        parts.append(f"=== Draft {i}: {'usable' if usable else 'NOT usable'} | {words} words | human score {ph} | "
                     f"logic {logic} | on topic {'yes' if r.get('faithful') else 'NO'} | style {style}\n{r['draft']}")
    head = note
    if check and usable_n == 0:
        head += "None of these drafts passed every check. Call write again, or give a more specific spark.\n\n"
    foot = ("\n\n---\nBefore using a draft: check every fact, name, number and citation against the spark. The model invents "
            "details. Keep your own edits small.")
    return head + "\n\n".join(parts) + foot


_SCORE_SNIPPET = (
    "import sys, json, contextlib, warnings\n"
    "warnings.filterwarnings('ignore')\n"
    "texts = json.loads(sys.stdin.read())\n"
    "from detector import load_detector\n"
    "with contextlib.redirect_stdout(sys.stderr):\n"
    "    ps = load_detector().predict_p_human(texts)\n"
    "print(json.dumps([float(p) for p in ps]))\n"
)


@mcp.tool(structured_output=False)
async def score_text(text: str, ctx: Context | None = None) -> str:
    """Grade a piece of text with the local grader: 0 to 100, higher reads more like a person wrote it. Real human text
    usually scores 60 to 90 depending on format. Use it after you have edited a draft from `write`. It is a rough guide,
    not a commercial detector, and it cannot tell whether the text makes sense.
    """
    text = (text or "").strip()
    if len(text) < 40:
        return "Error: the text is too short to grade (under 40 characters)."
    free = _free_memory_pct()
    if free is not None and free < MIN_FREE_PCT:
        return f"Not graded: only {free}% of memory is free and the grader needs to load a model. Try again later."
    code, out, err = await _run(["-c", _SCORE_SNIPPET], ctx, "grading", stdin=json.dumps([text]))
    if code != 0:
        return f"Error: the grader failed.\n{_tail(err)}"
    try:
        p = json.loads(out.strip().splitlines()[-1])[0]
    except Exception:
        return f"Error: could not read the grader's output.\n{_tail(err) or out[-400:]}"
    return f"human score {100 * p:.0f}/100 ({len(text.split())} words)"


if __name__ == "__main__":
    mcp.run("stdio")
