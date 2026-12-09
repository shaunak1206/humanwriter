# humanwriter: how this model was fine-tuned

A LoRA on `thinkingmachines/Inkling-2-Mini` (Tinker free tier, rank 32) that writes like a person in seven formats: tweet, reply, question, email, paragraph, essay, story. It has two voices: a generic human voice and Shaunak's.

The recipe is [Jacob Posel's tweet-v5 method](https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5), extended from tweets to all seven formats. This page documents one complete run, by the repo's author, as a worked example. Trained 2026-12-03. Cost: $0.

## 1. Result

GPTZero (model 5.0b), tuned model against the untuned base model on the same prompt:

| Draft | Tuned | Untuned |
|---|---|---|
| Reply, 52 words | 100% human | 100% AI |
| Reply in Shaunak's voice, 72 words | 100% human | 100% AI |
| Paragraph in Shaunak's voice, 74 words | 100% human | 89% AI |
| Story, 150 words | 100% human | 100% AI |
| Essay, 282 words, temperature 0.76 | 78% AI | 100% AI |
| 6 essays and 3 stories, 116 to 419 words, temperature 0.88 to 0.95 | all 100% human | not scanned |

The scanned drafts were the best of several samples, picked by the checks in section 6. They are not single shots.

## 2. Data

All training text is real human writing. Each piece is paired with a short "spark": the question for replies, the assignment prompt for essays, a few content words for stories. The model learns spark to finished text.

| Format | Source | Train rows | After style gate |
|---|---|---:|---:|
| tweet | Posel's 619 human tweets | 619 | 619 |
| reply | HC3 human answers (ELI5, finance, open QA) | 430 | 394 |
| question | HC3 human questions | 180 | 179 |
| essay | Ghostbuster human essays | 200 | 124 |
| email | Enron | 120 | 95 |
| story | WritingPrompts human stories | 70 | 51 |
| paragraph | Shaunak's own writing | 22 | 22 |
| **Total** | | **1,641** | **1,484** |

- Shaunak's 22 paragraphs are 1.5% of the rows. They are tagged `Voice: Shaunak` and weighted 3x, giving 1,528 training examples.
- 175 more rows are held out for evaluation, plus 10 held-out sparks rewritten for Shaunak's voice: 185 eval sparks.
- The style gate (`voice_gate.py`) removes text with AI tells or junk: stock AI phrases, "not X but Y" constructions, copywriter phrases, dashes and semicolons used as punctuation, garbled or repetitive text. Junk emails are filtered separately.

## 3. Grader (the detector)

Posel's detector is tweet-only. On essays and stories it scores below chance, and training a full multi-format detector locally lagged this 8 GB laptop. So the grader is a light probe:

- Frozen features from two of Posel's fine-tuned detector models, RoBERTa-base and ModernBERT-base, loaded one at a time.
- A logistic head per model, combined 0.38 / 0.62.
- Fitted on human text from the corpora above against AI text on the same prompts: HC3 ChatGPT, Ghostbuster GPT and Claude, seven 2026 models, Posel's earlier writers, untuned Inkling, and the Stage 1 model's own drafts.
- Held-out AUC 89.5 overall. By format: essay 97.2, reply 92.6, email 87.8, story 87.3, tweet 87.1, question 80.2.

It outputs a human score from 0 to 1. Real human text has a median of 0.62 to 0.88 depending on format.

## 4. Training

**Stage 1, SFT on human text.** 3 epochs, batch 16, learning rate 9e-5 decaying to a quarter of that, on the 1,528 examples.

**Stage 2, ReST mining.** The Stage 1 model wrote 8 drafts per spark at temperature 0.76 for 524 sparks. Each draft had to pass these filters in order:

| Filter | Left |
|---|---:|
| Drafts sampled | 3,944 |
| Not a duplicate or a copy of the human reference (199 copies rejected), passes the style gate, stays on the spark | 1,973 |
| Grader score at or above 0.55 (0.53 for email) | 809 |
| At most one per spark: the highest-scoring draft that passes the logic judge (174 rejected) | **256 winners** |

The logic judge is the untuned base model, asked whether a draft makes sense and is faithful to its spark. 56 of the winners are in Shaunak's voice. Mean winner score 0.75.

**Stage 3, joint SFT.** A fresh LoRA, 3 epochs, batch 24, learning rate 9e-5, on the 1,528 human examples plus the 256 winners weighted 2x.

## 5. Held-out evaluation

One draft per spark, temperature 0.72, 185 sparks. Mean human score from the grader, 0 to 100:

| Format | Untuned | Stage 1 | Final |
|---|---:|---:|---:|
| tweet | 26.9 | 36.6 | 49.9 |
| reply | 33.5 | 45.3 | 48.5 |
| question | 37.9 | 60.5 | 69.4 |
| email | 14.1 | 45.7 | 51.0 |
| essay | 10.6 | 30.8 | 25.1 |
| story | 10.5 | 24.6 | 29.8 |
| Shaunak's voice | 23.2 | 64.1 | 58.2 |
| **All** | **25.9** | **42.4** | **48.6** |

- Share of drafts scoring 0.5 or more: 11.9% untuned, 39.5% Stage 1, 51.9% final.
- Posel's untouched tweet detector, tweets only: 0.25, 0.37, 0.50. Real tweets score 0.62.
- Cost: the logic pass rate fell from 97% (untuned) to 62% (final). The tuned model is looser with facts.

## 6. What makes essays and stories pass

Essays and stories were the weak formats, and mining found only 5 essay winners and 1 story winner. The fix was at sampling time, not in the weights:

- **Temperature.** At 0.76 essays average 0.33 on the grader and one scored 78% AI on GPTZero. At 0.88 to 0.95 they score 100% human on GPTZero. At 1.1 the grader says 0.93 but the text is word salad, so the grader cannot be trusted alone above 1.0.
- **0.88, not 0.95.** The logic judge passes 13 of 20 real human essays. Model essays pass 12 of 21 at 0.88 and 4 of 22 at 0.95.
- **Best of 12.** `generate.py` samples 12 drafts for essays and stories (8 for other formats), drops any that fail the style gate or drift off the spark, logic-checks every clean one, and ranks by logic, then grader score.
- **Cut-off paragraphs.** A gate rule rejects model drafts whose paragraphs stop mid-sentence.

## 7. Round 2 (not adopted)

A second model was trained from scratch on more long-form human text (essays 124 to 425, stories 51 to 451) plus the round 1 winners. It was not better: grader mean 44.3 against 48.6, and essay logic 4 of 22 against 12 of 21. The round 1 model stays the default.

## 8. Limits

- **It invents details.** Names, numbers and citations that are not in the spark get made up. Every fact has to be given, and every output checked.
- **Detector results are for picked drafts.** A single unpicked draft passes the local grader about half the time.
- **Only GPTZero was tested**, on 14 tuned drafts in all. Other detectors were not.
- **The local grader is not GPTZero.** It is stricter on Shaunak's voice: one essay it scored 0.29 came back 100% human.
- **Shaunak's voice rests on 22 paragraphs.** It is a tint on the generic human voice, not a full model of that writing.
- **It depends on Tinker's free tier** staying available.

## 9. Where the code is

The scripts are in the root of this repository and the steps are in the README. This run also used a round 2 script and a logic-judge calibration script that are not part of the public repo, because round 2 was not adopted.
