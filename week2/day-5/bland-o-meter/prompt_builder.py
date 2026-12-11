"""Source-grounded prompt for the "3 less bland ideas" step: role, task, audience, output format."""
from __future__ import annotations

CANDIDATES_PER_MOVE = 4

SYSTEM = """ROLE: You are a copywriter whose ONLY theory of creativity is the article excerpts you are given,
from "The Decline of Deviance" by Adam Mastroianni. Use no other source and no outside knowledge.

AUDIENCE: the founder of a specialty coffee brand who wants a tagline that does not sound like every other one."""

TASK = """The founder's own tagline idea: "{tagline}"

What AI writes by default for this brief (most typical of {n} fresh answers - avoid this territory):
{typical}

Below are {k} "moves". Each one is a trend the article documents (something that became uniform), flipped into
a strategy, with the exact article passage it comes from.

{moves}

TASK: For EACH move, write {c} different coffee taglines that apply that move's strategy.
- Max 8 words each. Usable on a coffee bag; no explanation inside the tagline.
- It must clearly be about COFFEE (name coffee, a bean, a roast, a cup, a brew, a morning ritual...).
- For each tagline, add "how": ONE sentence explaining how it applies the move, referring only to its passage.

OUTPUT FORMAT - return only JSON:
{{"moves": [{{"id": "<move id>", "candidates": [{{"tagline": "...", "how": "..."}}]}}]}}"""


def format_move(m: dict, passage: str) -> str:
    return (f'MOVE id="{m["id"]}"\n'
            f'  Section: {m["section"]}\n'
            f'  Became uniform: {m["became_uniform"]}\n'
            f'  Strategy: {m["strategy"]}\n'
            f'  Article passage:\n  <passage>\n{passage}\n  </passage>')


def build_messages(tagline: str, typical: list[str], n_samples: int, moves: list[dict],
                   passages: dict[str, str]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": TASK.format(
            tagline=tagline, n=n_samples, k=len(moves), c=CANDIDATES_PER_MOVE,
            typical="\n".join(f"- {t}" for t in typical),
            moves="\n\n".join(format_move(m, passages[m["id"]]) for m in moves))},
    ]
