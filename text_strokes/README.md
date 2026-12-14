# text_strokes

Letters written in the air, saved as JSON Lines: one letter per line, with its strokes (the
fingertip's path in screen pixels) and, for practice letters, the right answer (`label`).

| File | What it is | Used by |
| --- | --- | --- |
| `practice.jsonl` | Letters written in practice mode (key **P**), each with its label | `finetune_letters.py`, `export_web.py` |
| `practice_from_drawings.jsonl` | 74 labelled letters picked from strokes drawn in the older Air Draw app | the self-test (`app.py --selftest`), `finetune_letters.py`, `export_web.py` |
| `old_practice_round1.jsonl` | An earlier practice round, kept for reference | nothing (its name does not start with `practice`, so fine-tuning skips it) |

Two more files are made on your own PC and are **never uploaded** (see `.gitignore`), because
they record everything you write:

- `letters.jsonl`: every letter written in Air Writer
- `letters_multi.jsonl`: every letter written in Multi Writer
