# Your writing goes here

Everything in this folder except this file is ignored by git. It stays on your machine.

Add one piece per `.txt` file, in a folder named for its format:

```text
my_voice/paragraph/why-i-like-robotics.txt
my_voice/email/extension-request.txt
my_voice/reply/answer-about-internships.txt
```

Formats: `tweet`, `reply`, `question`, `email`, `paragraph`, `essay`, `story`. A `.txt` directly in this folder counts as a paragraph.

Or drop in a `samples.jsonl` made with the sample tool on the project site.

Aim for 20 to 40 pieces you wrote yourself, on different topics, with no AI help. The full guide is in [docs/WHAT_TO_UPLOAD.md](../docs/WHAT_TO_UPLOAD.md).

Then run:

```bash
python prepare_my_samples.py --check
```

It reports what it found and what it skipped, and changes nothing.
