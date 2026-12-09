# Methodology

How the pipeline works and why each part is there. For the commands, see the [README](../README.md). For one complete run with every number, see [Shaunak_methodology.md](Shaunak_methodology.md).

The recipe is [Jacob Posel's tweet-v5 method](https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5). He built it for tweets. This repo extends it to seven formats and adds a personal voice.

## The idea

A language model asked to "write like a human" writes like a model imitating a human. Prompting does not fix that. Two things do:

1. **Train on real human text**, so the model's default output is human writing and not assistant writing.
2. **Select with checks**, at training time and at writing time, so only drafts that read as human and make sense get through.

## Sparks

Every training example is a pair: rough notes (a "spark") and a finished human-written piece.

```text
Format: reply
Spark: why do planes fly so high?
```

Sparks are deliberately sparse. Posel found that a detailed brief makes the model paraphrase the brief clause by clause, and that instructions like "write a high-signal post" trigger marketing prose. A sparse spark forces the model to supply the wording itself, the way the human author did.

A piece in your voice carries one more line:

```text
Format: email
Voice: Alex
Spark: ask prof for one day extension on lab report, was sick
```

## Data

| Format | Source | Spark |
|---|---|---|
| tweet | Posel's 619 human tweets | his sparse spark |
| reply | HC3 human answers (ELI5, finance) | the question |
| question | HC3 human questions | a few content words |
| essay | Ghostbuster human essays | the essay prompt |
| story | WritingPrompts human stories | opening content words |
| email | Enron emails | subject and content words |
| any | your own writing | notes for each piece |

Human text that happens to contain AI tells (em dashes, "In conclusion,", "not X but Y") is dropped before training, so the model never learns them from the corpus. Your own writing is kept as it is.

Your samples are repeated a few times (`weight`, default 3) so that a small number of pieces is not lost among 1,600 others, and no more than that so the model does not memorise them.

## The three stages

**Stage 1: supervised fine-tuning on human text.** A LoRA (rank 32) on Inkling-2-Mini, 3 epochs, batch 16, learning rate 9e-5 decaying to a quarter. After this the model already writes far more like a person, but unevenly.

**Stage 2: ReST mining** (rejection sampling, then self-training). The Stage 1 model writes 8 drafts per spark at temperature 0.76. Each draft goes through filters in order:

1. Not a copy of the human original for that spark.
2. Passes the style gate and stays on the spark.
3. Scores at or above the grader threshold (0.55, or lower for a format where real human text itself scores low).
4. Passes the logic judge.

The best surviving draft per spark is a "winner". If you have a voice, the same step also asks for replies, questions, emails and essays in your voice, and for paragraphs in your voice on topics you never wrote about. That is how a voice learned from one format reaches the others.

**Stage 3: joint fine-tuning.** A fresh LoRA trained on the human text plus the winners, weighted 2x. The winners are the model's own best work, so this stage pulls its average toward its best.

Posel tried reinforcement learning for this step first and it collapsed into repetition within a few steps. Mining then retraining does not collapse, because every training target has already passed the checks.

## The checks

**Style gate** (`voice_gate.py`). Regular expressions and counts, no model. Rejects antithesis ("not X, it's Y"), copywriter openers ("The #1 reason", "What if you"), stock AI phrases, em dashes, hashtags, markdown, sign-offs, repeated phrases, garbled tokens, and paragraphs that stop mid-sentence. Also rejects handles and URLs that are not in the spark.

**On-topic check.** At least a third of the spark's content words must appear in the draft.

**Grader** (`probe.py`). Posel's detector is three fine-tuned classifiers trained on tweets. On essays and stories it scores below chance, and fine-tuning new ones needs more memory than a small laptop has. So this repo keeps two of his models frozen, runs each forward once per text, and fits a small logistic classifier on their features using human and AI text from all seven formats. AI text includes drafts from the untuned base model and from your own Stage 1 model, so the grader learns what your writer's failures look like.

**Logic judge.** The untuned base model at temperature 0, asked for strict JSON: does the draft make sense, and is it faithful to the spark. A style-only filter will happily pass a fluent non sequitur, so this check is what keeps the mined data sane.

The logic judge is strict even on real writing. In our run it passed 13 of 20 real human essays. Read its pass rates against that, not against 100%.

## Writing

`generate.py` does a small version of Stage 2 every time: sample several drafts, gate them, grade them, logic-check them, return the best.

**Temperature matters for long text.** In our run, essays sampled at 0.76 read as AI to both the grader and GPTZero. At 0.88 to 0.95 they read as human. At 1.1 the grader scored them highest of all and the text was nonsense. So:

- Essays and stories default to 0.88 and 12 drafts. Other formats use 0.76 and 8 drafts.
- Above about 1.0, never trust the grader without the logic judge.
- `exp_temp.py` runs this sweep on your model.

## What it costs you

- **Facts.** The tuned model invents names, numbers and citations more readily than the base model. In our run the logic pass rate on single drafts fell from 97% to 62%. Everything that must be true goes in the spark, and every output gets checked.
- **Single-shot quality.** About half of single drafts pass the grader. The pipeline is built around picking, not around every draft being good.

## What is not claimed

- The grader is a rough local guide. It is not any commercial detector.
- One commercial detector was tested, on a small number of picked drafts.
- A voice learned from a few dozen samples is a tint on a generic human voice.
