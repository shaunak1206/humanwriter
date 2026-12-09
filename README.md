# humanwriter

Fine-tune a small model that writes like a person, and like you. Then use it from Claude Code, Codex or any MCP client.

- **Cost:** $0. Training runs on [Tinker](https://tinker.thinkingmachines.ai)'s free tier (`Inkling-2-Mini`, LoRA rank 32).
- **Hardware:** built and run on an 8 GB laptop. No GPU. Nothing heavy is trained locally.
- **Formats:** tweet, reply, question, email, paragraph, essay, story.
- **Your voice:** add 20 to 40 pieces of your own writing and the model learns a second voice tagged with your name.

Site with the walkthrough and a tool for packaging your writing: **https://humanwriter-black.vercel.app**

The method is [Jacob Posel's tweet-v5 recipe](https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5), extended from tweets to seven formats and to a personal voice. This repo is the code and the steps. It does not include a trained model: you train your own.

## How it works

1. **Train on real human text.** About 1,600 human-written pieces across the seven formats, each paired with rough notes (a "spark"). The model learns notes to finished text.
2. **Mine its best drafts.** The first model writes several drafts per spark. A draft is kept only if it passes a style gate, stays on the notes, scores as human on a local grader, and passes a logic check.
3. **Train again** on the human text plus those kept drafts.

To write, you give it notes. It samples several drafts, runs the same checks, and returns the best.

Full detail: [docs/METHODOLOGY.md](docs/METHODOLOGY.md). One complete run with every number: [docs/Shaunak_methodology.md](docs/Shaunak_methodology.md).

## Before you start

You need:

- Python 3.12
- A Tinker account and API key (free tier is enough)
- About 2 GB of free disk for the corpora and two small detector models
- A couple of hours, most of it waiting

## Step 1. Install

```bash
git clone https://github.com/shaunak1206/humanwriter.git
```

```bash
cd humanwriter
```

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
cp .env.example .env
```

Open `.env` and paste your Tinker API key after `TINKER_API_KEY=`. The file is in `.gitignore`.

Every command below uses `.venv/bin/python`.

## Step 2. Download the data

```bash
.venv/bin/python download_data.py
```

This fetches the public human-writing corpora (about 300 MB) and two detector models (about 1.1 GB) from the Hugging Face Hub. No account needed. The sources and their licenses are listed at the top of [download_data.py](download_data.py).

## Step 3. Add your own writing

Skip this step if you only want the generic human voice.

Read [docs/WHAT_TO_UPLOAD.md](docs/WHAT_TO_UPLOAD.md) first. In short: 20 to 40 pieces you wrote yourself, on different topics, with no AI help, in the formats you want back.

Put them in `my_voice/`, one piece per `.txt` file, in a folder named for the format:

```text
my_voice/paragraph/why-i-like-robotics.txt
my_voice/email/extension-request.txt
```

Or build one `samples.jsonl` with the tool on the site and drop it in `my_voice/`.

Describe your voice:

```bash
cp voice.example.json voice.json
```

Edit `voice.json`: your name, and one sentence about how you write. Then check what was found:

```bash
.venv/bin/python prepare_my_samples.py --check
```

When the report looks right, build the samples. This asks the base model on Tinker to write rough notes for each piece:

```bash
.venv/bin/python prepare_my_samples.py
```

Open `data/my_train.jsonl` and fix any notes that are wrong.

## Step 4. Build the training set

```bash
.venv/bin/python build_corpus.py
```

It prints how many pieces each format has, and how many of your own samples it found. Output goes to `data/`.

## Step 5. Check the setup

```bash
.venv/bin/python check_setup.py
```

A 3 minute live test: samples the base model, runs the logic judge, takes two training steps, and samples the result. It should end with `SMOKE OK`. If it fails here, fix that before spending time on training.

## Step 6. Train stage 1

```bash
.venv/bin/python train.py --stage sft
```

Three passes over the human text, on Tinker. Our runs averaged about 5 seconds per training step, which puts this stage at roughly half an hour. It is resumable: if it stops, run the same command again and it continues from the last finished pass.

At the end it writes sample drafts from the untuned model and from your new model to `runs/humanwriter_v1/negatives.jsonl`. The grader needs those next.

## Step 7. Fit the grader

```bash
.venv/bin/python probe.py fit --name v1 --extra runs/humanwriter_v1/negatives.jsonl
```

This is the only step that does real work on your machine. It runs about 6,000 texts through two small frozen detector models, one at a time, and fits a small classifier on top. It prints an AUC per format; ours was 89.5 overall.

It is the slowest local step. Close other heavy apps. Results are cached, so it can be stopped and restarted.

## Step 8. Mine and train the final model

```bash
.venv/bin/python train.py --stage rest
```

Mining took us about 20 minutes, then the final training about as long as stage 1. When it finishes it prints `[DONE]` and writes the checkpoint path to `runs/humanwriter_v1/summary.json`. Scores per format are in the same file.

## Step 9. Find your temperature (optional)

```bash
.venv/bin/python exp_temp.py --temps 0.76 0.88 0.95 --logic
```

Essays and stories are sensitive to sampling temperature. Too low and they read as AI; too high and they stop making sense while the grader still likes them. In our run 0.88 was the setting that worked, and it is the default. This script shows you the trade-off for your model.

## Step 10. Write

```bash
.venv/bin/python generate.py --format reply --spark "why do planes fly so high? thinner air, less drag, above the weather"
```

In your voice:

```bash
.venv/bin/python generate.py --format email --voice me --spark "ask prof for a one day extension on the lab report, was sick"
```

It prints the top 3 drafts with their checks. Put every fact that must be true in the spark. The model invents details it is not given.

## Step 11. Connect it to your assistant (MCP)

`mcp_server.py` exposes two tools: `write` and `score_text`. Register it with the full path to `run.sh`.

Claude Code:

```bash
claude mcp add --scope user humanwriter -- /full/path/to/humanwriter/run.sh
```

Codex:

```bash
codex mcp add humanwriter -- /full/path/to/humanwriter/run.sh
```

For Codex, also add these lines under `[mcp_servers.humanwriter]` in `~/.codex/config.toml`, because a call can take longer than its default limit and it asks for approval on each call otherwise:

```toml
startup_timeout_sec = 30
tool_timeout_sec = 900

[mcp_servers.humanwriter.tools.write]
approval_mode = "approve"

[mcp_servers.humanwriter.tools.score_text]
approval_mode = "approve"
```

Start a new session and ask for something written. The server's instructions tell the assistant when to use it and to put all the context in the notes. Edit the `INSTRUCTIONS` text at the top of [mcp_server.py](mcp_server.py) to change that.

## What to expect

From the one full run documented in [docs/Shaunak_methodology.md](docs/Shaunak_methodology.md):

- On held-out prompts, the share of single drafts the grader scored as human went from 12% (untuned) to 52% (final).
- 14 picked drafts were scanned on GPTZero. Thirteen came back 100% human, including nine essays and stories of 116 to 419 words. The one failure was an essay sampled at the old, lower temperature.
- The logic pass rate fell from 97% to 62%. The tuned model is looser with facts.

## Limits

- **It invents details.** Names, numbers and citations that are not in your notes get made up. Check every output.
- **Best-of-several, not single shot.** A single draft passes the grader about half the time. The checks pick the good ones.
- **One detector was tested.** Passing one detector says little about another, and detectors change.
- **A small sample of your writing gives a tint, not a clone.**
- **English only.**
- **It depends on Tinker's free tier** and on the public datasets staying available. `download_data.py --check` tells you if a source has moved.

## Use it honestly

This is a tool for writing in your own voice from your own notes. Where a class, employer or publication has rules about AI assistance, those rules apply to text made this way too.

## Files

| File | Step | What it does |
|---|---|---|
| `download_data.py` | 2 | Fetches corpora and detector models |
| `prepare_my_samples.py` | 3 | Turns your writing into training samples |
| `voice_config.py` | 3 | Reads `voice.json` |
| `build_corpus.py` | 4 | Builds the training and grader sets |
| `check_setup.py` | 5 | Live test of the Tinker path |
| `train.py` | 6, 8 | The three training stages and evaluation |
| `probe.py`, `detector.py` | 7 | The grader |
| `exp_temp.py` | 9 | Temperature sweep |
| `generate.py` | 10 | Write with your model |
| `mcp_server.py`, `run.sh` | 11 | MCP server |
| `voice_gate.py`, `textnorm.py`, `tinker_common.py` | all | Style gate, text clean-up, Tinker helpers |

## Credits

- Method, tweet data and detector models: [Jacob Posel](https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5) (MIT). `voice_gate.py` reimplements his `voice_gate_v5`.
- Corpora: HC3, Ghostbuster, WritingPrompts, Enron, ELI5 human-vs-AI. See [download_data.py](download_data.py).
- Base model: Inkling-2-Mini by Thinking Machines, trained through Tinker.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The datasets and models it downloads keep their own licenses.
