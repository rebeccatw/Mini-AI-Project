# Bland-o-Meter: tagline edition

**Enter a brief and a tagline idea for any brand or product. The app tells you how bland it is, then gives you 3 less
bland ideas, each based on Adam Mastroianni's article
[*The Decline of Deviance*](https://www.experimental-history.com/p/the-decline-of-deviance).**

The article argues that culture is converging on the average: films are mostly sequels, cafés look the same, and
"Brands? More like... Blands." An LLM is the strongest averaging machine we have, so this app uses it as the
yardstick for "bland".

```
Brief for the AI (press Enter for the default):
[Write a tagline for a specialty coffee brand]
> Write a tagline for a tea brand

Your tagline idea:
> Coffee, crafted with care

  Blandness  ██████████████████████████░░░░  87/100
  Verdict    very bland. This is what AI writes by default.
  AI default "Crafted for the Curious Cup." (10 of 30 answers)

Want 3 less bland ideas, based on 'The Decline of Deviance'? [y/n] > y

  1. "A roast with no franchise ending"  blandness 5
     from: 4. Culture Is Stagnating
  2. "Rebel roast, not index-funded"     blandness 7
     from: The Statue Of Limitations
  3. "Roast for leaving the usual map"   blandness 17
     from: 3. People Are Staying Put

✓ Saved: output/2026-12-11_10-41-17_less-bland-taglines.md
```

## How it works

1. **The AI default (the yardstick).** The entered brief is sent to
   `gpt-5.5` **30 times, each in a fresh conversation**, which is what 30 different people would get. Result: only 10
   different answers, with "Crafted for the Curious Cup" 10 times. The 30 answers are cached in `output/cache/`, so the
   yardstick is the same on every run.
2. **Blandness score.** Your tagline and the 30 answers are turned into embeddings (vectors of meaning). Blandness =
   cosine similarity to the average of the 30 answers, scaled so that the median AI answer = 100 and a similarity of
   0.20 or less = 0.
3. **The article as ground truth.** `build_moves.py` turned the article, once, into `data/moves.json`: 8 "moves". Each
   one is a trend the article documents (what became uniform), flipped into a creative strategy, with a short
   quote and the paragraph numbers it comes from. **Code checks every quote word for word** against the article,
   at build time and again on every run. The file can be read and edited by hand.
4. **3 less bland ideas.** For each move, only *that move's own article paragraphs* are sent to the model, which
   writes 4 taglines (32 candidates in total). The meter scores all of them. The least bland candidate per move
   is kept, anything below 5 is dropped as off-brief, and the 3 least bland ideas from **3 different article
   sections** are saved.
   If your own tagline scores below 5, it is already far outside the AI default and the app stops after saving the score.

## Why not just prompt ChatGPT?

A strong model *could* build this if you prompted it well enough. Then you would have built software. The product
is that already-built, calibrated instrument:

- **Independent samples, not one conversation.** If you ask a chat for "30 options", it sees its earlier options and
  spreads them out on purpose. Only fresh conversations show the real default, which is what your competitors get too.
- **A fixed yardstick.** The same tagline gets the same score every time, so drafts can be compared.
- **Selection by measurement.** 32 candidates are generated and the meter picks the winners. A chat answer can't
  check how bland its own answer is.
- **Deterministic grounding.** Quotes are checked in code instead of trusting the model.

## Required decisions

| Decision | Answer |
|---|---|
| Source | *The Decline of Deviance*, Adam Mastroianni, Experimental History (2025). Public article, saved to `data/` |
| Content task | Score a tagline's blandness; on request, write 3 less bland, article-grounded alternatives |
| Audience | Founders and marketers of a brand or product |
| Content artifact | `output/<date-time>_less-bland-taglines.md`: 3 sections, each with tagline, score, article section, what became uniform, quote, strategy, how the tagline applies it, and the passage sent to the AI |
| Output format | Markdown |
| LLM provider and model | OpenAI `gpt-5.5` (text) + `text-embedding-3-small` (embeddings), one API key |
| Context method | **Selected context per strategy**: each move in `moves.json` points to 1–3 paragraphs, and only those are sent with it. `build_moves.py` uses **direct injection** of the full article (~5.7k tokens) |
| Why this fits one source | The article is small enough to inject whole for the one-time extraction, so retrieval isn't needed. For the ideas, sending only each move's own paragraphs ties every tagline to a specific, checkable passage instead of "something in the article". A fixed mapping is fully reproducible, which similarity-based retrieval isn't. |
| Known limitation | Blandness measures distance from the AI default, not quality. A human still has to judge the ideas |

## Setup

```bash
cd week2/day-5/bland-o-meter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY
```

Environment variables: `OPENAI_API_KEY` (required), `OPENAI_MODEL` (default `gpt-5.5`),
`OPENAI_EMBED_MODEL` (default `text-embedding-3-small`).

## Run

```bash
python app.py                                          # interactive: brief, then tagline
python app.py --brief "Write a tagline for a specialty coffee brand" --tagline "Coffee, crafted with care" --yes   # non-interactive
python app.py --brief "Write a tagline for a tea brand" --tagline "Tea, but stranger" --yes
```

One-time preparation (already done, and the results are in the repo):

```bash
python -c "import source_loader; source_loader.fetch_source()"   # re-download the article into data/
python build_moves.py                                            # rebuild data/moves.json from the article
```

Options: `--n 30` (yardstick size), `--refresh-baseline` (re-sample the 30 AI answers).
A run takes about 35 seconds with the cached yardstick.

## Files

| File | Role |
|---|---|
| `app.py` | entry point: input → score → ask → 3 ideas → save |
| `source_loader.py` | download, clean, inspect, and number the article's paragraphs |
| `build_moves.py` | one-time: article → `data/moves.json` (quotes verified) |
| `meter.py` | AI-default sampling and cache, embeddings, blandness score, quote check |
| `prompt_builder.py` | grounded prompt: role, audience, task, JSON output format |
| `llm_client.py` | OpenAI chat + embeddings, retries, JSON format check |
| `output_writer.py` | writes the date-time-prefixed markdown file and the score history |
| `data/` | the article (`the-decline-of-deviance.md`) and `moves.json` |
| `output/` | generated idea files, `results.jsonl` (briefs/taglines/scores) + `cache/` (the fixed yardstick) |

## Error handling

| Case | Behaviour |
|---|---|
| Article file missing | `✗ Source problem: Source file not found …` |
| Article has no usable text | `✗ Source problem: … only N usable characters (minimum 1000)` |
| `moves.json` missing, or fewer than 3 quotes verified | `✗ Source problem: … Run python build_moves.py` |
| Empty tagline | `✗ Missing input: please type a tagline idea.` |
| LLM call fails | Retries transient errors twice, but not auth or unknown-model errors → `✗ LLM call failed: …` |
| Output doesn't match the format | JSON parsed and keys checked, with one corrective retry; fewer than 3 usable ideas → `✗ Output format problem: …` |

## Limitation and next improvement

- **Limitation:** the score measures distance from the AI default, not quality or brand fit. The cutoffs (0.20 =
  score 0, below 5 = off-brief) were set by hand on one embedding model.
- **Next improvement:** an LLM judge that checks each idea still fits the selected brief, and a baseline drawn
  from several models (OpenAI + Claude + Gemini) to measure the "average of all AI".
