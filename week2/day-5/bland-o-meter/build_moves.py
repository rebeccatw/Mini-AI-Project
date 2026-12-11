"""One-time step: turn the article into data/moves.json - the ground truth for the ideas.

Each "move" = one trend the article documents (what became uniform), flipped into a creative strategy,
with a short VERBATIM quote and the paragraph ids it is based on. Quotes are checked by code.
Review/edit data/moves.json by hand afterwards; app.py only reads it.

  python build_moves.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import meter
import source_loader as src
from llm_client import FormatError, LLMClient, LLMError

MOVES_PATH = Path(__file__).parent / "data" / "moves.json"

PROMPT = """Below is the article "The Decline of Deviance" with numbered paragraphs.

Extract 8 "moves". Each is something the article says became more uniform, safe or conventional, flipped into a
creative strategy a copywriter could apply to a brand or product tagline. Cover different parts of the article:
- 5 from the numbered trend sections (pick the ones most usable for a brand tagline),
- 1 from the cause section "WE CARE MORE ABOUT BEING ALIVE" (risk-aversion, reputation),
- 2 from the conclusion "THE STATUE OF LIMITATIONS" (e.g. the artist who acted without permission).

Rules:
- Use ONLY what the article says. No outside knowledge.
- "quote": one short sentence or phrase copied EXACTLY from the article (max 25 words), the clearest evidence.
- "paragraphs": the 1-3 paragraph ids the trend is based on, e.g. ["P12", "P13"].

Return only JSON:
{{"moves": [{{"id": "short-kebab-id", "section": "section heading as in the article",
  "became_uniform": "what the article says became uniform/safe (1 sentence)",
  "strategy": "the flipped creative strategy (1 sentence, imperative)",
  "quote": "...", "paragraphs": ["P.."]}}]}}

<article>
{context}
</article>"""


def main() -> int:
    try:
        text = src.load_source()
        context = src.select_context(text)
        client = LLMClient()
        data = client.chat_json([{"role": "user", "content": PROMPT.format(context=context)}], ["moves"])
    except (src.SourceError, LLMError, FormatError) as e:
        print(f"✗ {e}")
        return 1

    n_paras = len(src.split_paragraphs(text))
    moves = []
    for m in data["moves"]:
        ok_quote = meter.verify_quote(m.get("quote", ""), text)
        ok_paras = all(p.startswith("P") and p[1:].isdigit() and 1 <= int(p[1:]) <= n_paras
                       for p in m.get("paragraphs", []))
        status = "✓" if ok_quote and ok_paras else "✗ dropped"
        print(f"{status}  {m.get('id')}: \"{m.get('quote')}\" {m.get('paragraphs')}")
        if ok_quote and ok_paras:
            moves.append(m)

    if len(moves) < 3:
        print("✗ Fewer than 3 verified moves - rerun.")
        return 1
    MOVES_PATH.write_text(json.dumps({"source": src.SOURCE_URL, "moves": moves}, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(moves)} verified moves to {MOVES_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
