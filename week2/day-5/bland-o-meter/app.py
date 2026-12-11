"""Bland-o-Meter: tagline edition.

1. You type a brief and a tagline idea for a brand or product.
2. The app scores how bland it is (0-100) against what the AI writes by default
   (30 fresh-conversation answers to the same brief, cached as a fixed yardstick).
3. On request, it writes 3 less bland ideas, each based on one strategy from the article
   "The Decline of Deviance" (data/moves.json), and saves them to output/<date-time>_less-bland-taglines.md.

  python app.py
  python app.py --brief "Write a tagline for a specialty coffee brand" --tagline "Coffee, crafted with care" --yes
  python app.py --brief "Write a tagline for a tea brand" --tagline "Tea, but stranger" --yes
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import meter
import source_loader as src
from llm_client import FormatError, LLMClient, LLMError
from output_writer import write_ideas, write_result
from prompt_builder import CANDIDATES_PER_MOVE, build_messages

BRIEF = "Write a tagline for a specialty coffee brand"
MIN_BLANDNESS = 5  # below this a tagline is so far from the brief's answers that it's likely off-brief
MOVES_PATH = Path(__file__).parent / "data" / "moves.json"


def verdict(score: int) -> str:
    if score >= 80:
        return "very bland. This is what AI writes by default."
    if score >= 50:
        return "fairly bland. It's in the AI's comfort zone."
    if score >= 25:
        return "fairly original."
    return "original. Far from the AI default."


def bar(score: int, width: int = 30) -> str:
    filled = round(score / 100 * width)
    return "█" * filled + "░" * (width - filled)


def load_moves(text: str) -> list[dict]:
    if not MOVES_PATH.exists():
        raise src.SourceError(f"{MOVES_PATH.name} not found. Run `python build_moves.py` first.")
    moves = json.loads(MOVES_PATH.read_text(encoding="utf-8"))["moves"]
    for m in moves:  # ground-truth check on every run: quote must still be verbatim in the article
        m["verified"] = meter.verify_quote(m["quote"], text)
    return moves


def passage_for(move: dict, paragraphs: list[str]) -> str:
    return "\n\n".join(f"[{p}] {paragraphs[int(p[1:]) - 1]}" for p in move["paragraphs"])


def generate_ideas(client, brief, tagline, yard, moves, paragraphs, n) -> list[dict]:
    passages = {m["id"]: passage_for(m, paragraphs) for m in moves}
    data = client.chat_json(build_messages(brief, tagline, yard.most_typical(5), n, moves, passages), ["moves"])
    by_id = {m["id"]: m for m in moves}

    cands = [(by_id[g["id"]], c) for g in data["moves"] if g.get("id") in by_id
             for c in g.get("candidates", []) if isinstance(c, dict) and c.get("tagline")]
    if not cands:
        raise FormatError("The model returned no usable taglines.")
    vecs = meter.embed(client, [c["tagline"] for _, c in cands])

    best: dict[str, dict] = {}  # least bland candidate per move that is still on-brief
    for (move, c), v in zip(cands, vecs):
        s = yard.score(v)
        if s["blandness"] < MIN_BLANDNESS:
            continue
        if move["id"] not in best or s["blandness"] < best[move["id"]]["score"]["blandness"]:
            best[move["id"]] = {"tagline": meter._clean(c["tagline"]), "how": c.get("how", ""),
                                "score": s, "move": move, "passage": passages[move["id"]]}
    picks, sections = [], set()  # 3 ideas from 3 different article sections
    for idea in sorted(best.values(), key=lambda x: x["score"]["blandness"]):
        if idea["move"]["section"] not in sections:
            picks.append(idea)
            sections.add(idea["move"]["section"])
    if len(picks) < 3:
        raise FormatError(f"Only {len(picks)} usable ideas came back. Try again.")
    return picks[:3]


def main() -> int:
    ap = argparse.ArgumentParser(description="Bland-o-Meter: how bland is your tagline?")
    ap.add_argument("--tagline", help="your tagline idea (otherwise you are asked)")
    ap.add_argument("--brief",
                    help=f"the task given to the AI (default: {BRIEF!r})")
    ap.add_argument("--yes", action="store_true", help="generate the 3 ideas without asking")
    ap.add_argument("--n", type=int, default=30, help="AI answers in the yardstick (default 30)")
    ap.add_argument("--refresh-baseline", action="store_true", help="re-sample the AI default answers")
    args = ap.parse_args()

    print("\nBLAND-O-METER: how close is your tagline to what AI writes by default?\n")
    try:
        try:
            if args.brief is None:
                entered_brief = input(
                    f"Brief for the AI (press Enter for the default):\n[{BRIEF}]\n> "
                ).strip()
                brief = entered_brief or BRIEF
            else:
                brief = args.brief.strip()

            tagline = args.tagline or input("Your tagline idea:\n> ").strip()
        except EOFError:
            brief = args.brief.strip() if args.brief is not None else BRIEF
            tagline = ""
        if not tagline:
            print("✗ Missing input: please type a tagline idea.")
            return 2

        if not brief:
            print("✗ Missing input: the brief must not be empty.")
            return 2

        text = src.load_source()
        paragraphs = src.split_paragraphs(text)
        moves = [m for m in load_moves(text) if m["verified"]]
        if len(moves) < 3:
            raise src.SourceError("Fewer than 3 moves have verified quotes. Re-run build_moves.py.")
        client = LLMClient()

        cached = meter.is_cached(client, brief, args.n) and not args.refresh_baseline
        print(f"\nComparing with {args.n} answers {client.model} gives when asked fresh"
              f"{' (cached)' if cached else ' (sampling now, ~30s)'} ...")
        samples = meter.sample_independent(client, brief, args.n, refresh=args.refresh_baseline)
        vecs = meter.embed(client, samples + [tagline])
        yard = meter.Yardstick(samples, vecs[:-1])
        score = yard.score(vecs[-1])
        groups = meter.group_counts(samples)

        print(f"\n  Blandness  {bar(score['blandness'])}  {score['blandness']}/100")
        print(f"  Verdict    {verdict(score['blandness'])}")
        print(f'  AI default "{groups[0][0]}" ({groups[0][1]} of {args.n} answers)')
        print(f'  Closest    "{score["ai_twin"]}"')

        write_result({
            "brief": brief, "tagline": tagline, "score": score,
            "model": client.model, "n": args.n,
        })
        print("  Result saved to output/results.jsonl")

        if score["blandness"] < MIN_BLANDNESS:
            print("\nYour tagline is already very far from the AI default. No additional ideas needed.")
            return 0

        if not args.yes:
            try:
                ans = input("\nWant 3 less bland ideas, based on 'The Decline of Deviance'? [y/n] > ")
            except EOFError:
                ans = "n"
            if ans.strip().lower() not in ("y", "yes", "j", "ja"):
                print("OK, bye.")
                return 0

        print(f"\nWriting {CANDIDATES_PER_MOVE} taglines for each of {len(moves)} article strategies, "
              f"keeping the least bland ...")
        ideas = generate_ideas(client, brief, tagline, yard, moves, paragraphs, args.n)
        print()
        for i, idea in enumerate(ideas, 1):
            print(f"  {i}. \"{idea['tagline']}\"  blandness {idea['score']['blandness']}")
            print(f"     from: {idea['move']['section'].title()}")

        path = write_ideas({
            "brief": brief, "tagline": tagline, "tagline_score": score, "model": client.model, "n": args.n,
            "groups": groups, "ideas": ideas, "source_url": src.SOURCE_URL,
            "n_moves": len(moves), "per_move": CANDIDATES_PER_MOVE,
            "quotes_ok": f"{len(moves)}/{len(moves)} verified",
        })
        shown = path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path
        print(f"\n✓ Saved with the article strategy and quote for each idea:\n  {shown}")
        return 0
    except src.SourceError as e:
        print(f"✗ Source problem: {e}")
    except LLMError as e:
        print(f"✗ LLM call failed: {e}")
    except FormatError as e:
        print(f"✗ Output format problem: {e}")
    except KeyboardInterrupt:
        print("\nCancelled.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
