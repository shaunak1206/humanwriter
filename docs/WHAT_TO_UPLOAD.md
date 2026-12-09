# What writing to add

The model learns your voice from the pieces you put in `my_voice/`. What you pick matters more than how much you pick. This page says what to add, what to leave out, and how much.

## The short version

- **20 to 40 pieces** you wrote yourself, with no AI help and no editor.
- **The kind of writing you want back.** If you want it to write your emails and application answers, add emails and application answers.
- **Different topics.** Twenty pieces on twenty subjects beat forty pieces on three.
- **Plain prose.** No bullet lists, tables, code or headings.

## What works well

| Kind of writing | File it as | Why it works |
|---|---|---|
| Answers to application or survey questions | `paragraph` | One idea each, in your natural register |
| Discussion posts, forum answers, explanations to a friend | `reply` | You explaining something in your own words |
| Emails you actually sent | `email` | Shows how you open, ask, and sign off |
| One paragraph lifted from a longer piece | `paragraph` | Splitting a long piece gives several samples |
| Personal essays, reflections, blog posts | `essay` | Shows how you connect paragraphs |
| Posts you wrote for X or similar | `tweet` | Short register, lowercase habits, punctuation |
| Short fiction | `story` | Only if you want stories back |

Older writing is good. Anything you wrote before you started using AI tools is safe to treat as yours.

## What to leave out

| Leave out | Why |
|---|---|
| Anything an AI wrote or polished | The model would learn the AI's habits and call them yours |
| Text an editor or teacher rewrote | Same problem: it is partly their voice |
| Group documents | Not one voice |
| Résumé bullets, slides, lists, tables, code | The pipeline is built for prose, and drafts with list formatting are rejected by the style gate |
| Templates and boilerplate | The model memorises repeated text and repeats it |
| Pieces that are mostly quotes | The quoted words are someone else's |
| Text that is not in English | The corpora and the grader are English only |
| Anything with secrets or private details about other people | A fine-tuned model can repeat its training text word for word |

On that last row: remove phone numbers, addresses, passwords and other people's names before you add a piece. Treat the trained model as if it could recite your samples.

## How much

| Pieces | What to expect |
|---|---|
| Under 15 | Too thin. The script warns you. The model mostly writes in the generic human voice |
| 20 to 40 | The tested range. The run in `docs/Shaunak_methodology.md` used 22 paragraphs for training and 4 for evaluation |
| 40 to 120 | Fine, and likely a stronger voice. Not tested here |
| Over 120 | Starts to crowd out the 1,600 general human texts. Keep your best 60 |

Each piece is repeated 3 times in training (`weight` in `voice.json`). With 22 pieces that made your writing about 4% of the examples. That small share is deliberate: the general corpus teaches the model to write like a person, and your pieces tint that toward you.

With around 20 samples, expect a tint and not a clone. The model picks up sentence length, punctuation habits and typical transitions. It will not know your opinions or your life. Those go in the notes you give it each time.

## Length of each piece

The script skips pieces outside these limits and tells you which.

| Format | Characters | Roughly |
|---|---|---|
| tweet | 35 to 650 | up to about 100 words |
| question | 12 to 240 | one sentence |
| reply | 60 to 1,500 | 10 to 250 words |
| email | 40 to 1,300 | up to about 220 words |
| paragraph | 120 to 1,800 | 20 to 300 words |
| essay | 500 to 4,800 | 80 to 800 words (cut to about 2,200 characters for training) |
| story | 300 to 4,200 | 50 to 700 words (cut to about 2,000 characters) |

If a piece is too long for its format, split it into paragraphs or file it as an essay.

## Which formats to mix

One format is enough. The pipeline carries your voice to the other formats by asking the first-stage model for replies, emails, questions and essays in your voice and keeping the ones that pass every check.

Two or three formats give a steadier result. A good mix if you have it:

- 15 to 25 paragraphs
- 5 to 10 emails
- 5 to 10 replies

## How to add it

**Option A, files.** One piece per `.txt` file, in a folder named for the format:

```text
my_voice/paragraph/why-i-like-robotics.txt
my_voice/email/extension-request.txt
my_voice/reply/answer-about-internships.txt
```

A `.txt` placed directly in `my_voice/` counts as a paragraph.

**Option B, one file.** Use the sample tool on the project site. You paste or drop your pieces, pick a format for each, and it downloads `samples.jsonl`. Put that file in `my_voice/`. The tool runs in your browser and sends nothing anywhere.

You can use both at once. Duplicates are dropped.

## Notes for each piece ("sparks")

Training pairs each piece with rough notes: what someone might jot down before writing it. The model learns to go from notes to finished text, which is how you will use it later.

You do not have to write them. `prepare_my_samples.py` asks the untuned base model to write notes from each piece. Read them afterwards in `data/my_train.jsonl` and fix any that are wrong.

If you want to write your own, which is better:

- 8 to 25 words, lowercase fragments, commas between them.
- The point, the key facts, names and numbers. No full sentences copied from the piece.
- For a reply, start with the question being answered.

Example for an email asking for an extension:

```text
ask prof for one day extension on lab report, was sick tuesday, can send draft tonight
```

Save it next to the piece as `extension-request.spark.txt`, or put it in the `spark` field of `samples.jsonl`.

## Describing your voice (`voice.json`)

Copy `voice.example.json` to `voice.json` and fill in:

- **`name`**: the tag the model learns. Your first name is fine.
- **`description`**: one sentence of habits someone could check by reading your text.

Good descriptions name things you can count or see:

```text
long plain sentences, repeats the key nouns instead of swapping in synonyms, few commas, plain transitions like Also and However
```

```text
short sentences, lowercase starts, dry jokes in parentheses, rarely uses exclamation marks
```

Weak descriptions are adjectives: "engaging, thoughtful, authentic". The model cannot act on those.

Two optional fields:

- **`banned_words`**: words you never use. A draft in your voice that contains one is rejected.
- **`allow`**: style rules to switch off for your voice. For example, if you really do write with em dashes, add `"em_dash"`.

Do not change `name` or `description` after training. They are part of the prompt the model was trained on.

## Where your writing goes

- `my_voice/`, `voice.json` and `data/` are in `.gitignore`. They are never committed.
- The notes step sends each piece to Tinker once (skip it with `--no-tinker`).
- Training sends your pieces to Tinker, because that is where the model is trained.
- Nothing is sent anywhere else.
