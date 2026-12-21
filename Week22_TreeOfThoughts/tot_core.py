"""Core Game of 24 utilities, exact solver, problem pools, and answer verification."""

from __future__ import annotations

import ast
import itertools
import operator
import random
import re
from fractions import Fraction
from typing import Iterable, Sequence

TARGET = 24


def search_space() -> list[int]:
    """Candidate step counts per depth for 4 numbers: C(n, 2) * 6."""
    return [36, 18, 6]


def fmt(v: Fraction | int) -> str:
    """Format a Fraction or int cleanly."""
    f = Fraction(v)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _solve_expr(state: Sequence[Fraction]) -> str | None:
    """Return a valid expression string reaching TARGET from state, or None."""
    items = [(Fraction(x), fmt(x)) for x in state]

    def rec(cur: list[tuple[Fraction, str]]) -> str | None:
        if len(cur) == 1:
            return cur[0][1] if cur[0][0] == TARGET else None
        for i, j in itertools.combinations(range(len(cur)), 2):
            rest = [cur[k] for k in range(len(cur)) if k not in (i, j)]
            (a, sa), (b, sb) = cur[i], cur[j]
            cands: list[tuple[Fraction, str]] = [
                (a + b, f"({sa} + {sb})"),
                (a * b, f"({sa} * {sb})"),
                (a - b, f"({sa} - {sb})"),
                (b - a, f"({sb} - {sa})"),
            ]
            if b != 0:
                cands.append((a / b, f"({sa} / {sb})"))
            if a != 0:
                cands.append((b / a, f"({sb} / {sa})"))
            for val, expr in cands:
                ans = rec(rest + [(val, expr)])
                if ans is not None:
                    return ans
        return None

    return rec(items)


def reachable(state: Iterable[Fraction | int]) -> bool:
    """Return True if TARGET (24) is reachable from the given numbers."""
    seq = [Fraction(x) for x in state]
    if not seq:
        return False
    return _solve_expr(seq) is not None


# Curated solvable Game of 24 hands:
# - "unique" hands: 4 distinct digits, solvable
# - "fraction" hands: classic hands requiring fractional intermediate steps
_UNIQUE_HANDS: list[tuple[int, int, int, int]] = [
    (1, 2, 3, 4),
    (1, 2, 4, 6),
    (1, 3, 4, 6),
    (1, 3, 5, 7),
    (1, 4, 5, 6),
    (2, 3, 4, 5),
    (2, 3, 6, 8),
    (2, 4, 6, 8),
    (2, 5, 7, 8),
    (3, 4, 5, 6),
    (3, 4, 7, 8),
    (3, 5, 7, 9),
    (4, 5, 6, 7),
    (4, 5, 7, 8),
    (4, 6, 7, 9),
    (5, 6, 7, 8),
]

_FRACTION_HANDS: list[tuple[int, int, int, int]] = [
    (3, 3, 8, 8),
    (1, 5, 5, 5),
    (1, 3, 4, 6),
    (1, 4, 5, 6),
    (2, 5, 5, 10),
    (2, 7, 7, 10),
    (3, 3, 7, 7),
    (4, 4, 7, 7),
]


def pool(kind: str = "unique") -> list[tuple[int, int, int, int]]:
    """Return a pool of 4-number Game of 24 hands."""
    if kind == "fraction":
        return list(_FRACTION_HANDS)
    if kind == "unique":
        return list(_UNIQUE_HANDS)
    return list(dict.fromkeys(_UNIQUE_HANDS + _FRACTION_HANDS))


def ranked() -> list[dict]:
    """Return ranked problem dicts with 'nums', 'n_solutions', 'needs_fraction', and 'example'."""
    rows: list[dict] = []
    for nums in dict.fromkeys(_UNIQUE_HANDS + _FRACTION_HANDS):
        ex = _solve_expr([Fraction(n) for n in nums]) or ""
        rows.append({
            "nums": nums,
            "n_solutions": 1 if ex else 0,
            "needs_fraction": nums in _FRACTION_HANDS,
            "example": f"{ex} = 24" if ex else "",
        })
    return rows


def pick_problems(n: int, seed: int = 0, kind: str = "unique") -> list[tuple[int, int, int, int]]:
    """Deterministically sample n hands from the requested pool."""
    items = pool(kind)
    rng = random.Random(seed)
    if n >= len(items):
        rng.shuffle(items)
        return items
    return rng.sample(items, n)


def extract_expression(text: str) -> str:
    """Extract the final arithmetic expression from an LLM response."""
    if not text:
        return ""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        m = re.search(r"(?:Answer\s*:\s*)(.+)", ln, flags=re.IGNORECASE)
        if m:
            expr = m.group(1).strip()
            expr = re.split(r"\s*=\s*24\b", expr)[0].strip()
            return expr
    last = lines[-1]
    last = re.split(r"\s*=\s*24\b", last)[0].strip()
    return last


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval_ast(node: ast.AST, used: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, used)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        val = int(node.value)
        if val != node.value:
            raise ValueError("Non-integer literal")
        used.append(val)
        return Fraction(val)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval_ast(node.operand, used)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left = _eval_ast(node.left, used)
        right = _eval_ast(node.right, used)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero")
        return _OPS[type(node.op)](left, right)
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def check_answer(text: str, nums: Sequence[int]) -> tuple[bool, str]:
    """Verify that text contains a valid expression using nums once that equals 24."""
    expr = extract_expression(text)
    if not expr:
        return False, ""
    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        val = _eval_ast(tree, used)
        ok = (val == TARGET) and (sorted(used) == sorted(int(x) for x in nums))
        return ok, expr
    except Exception:
        return False, expr
