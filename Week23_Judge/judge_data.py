#!/usr/bin/env python3
"""Week 23 | ResearchRebuilt — LLM-as-a-Judge: test data with KNOWN winners (no API calls).

The paper needs human votes to know which answer is better. We avoid that: every pair
below is built so that the better answer is known by construction (a right answer vs a
wrong answer to a word problem with a computed solution), and every number is verified
by a second, independent calculation in verify_all().

Each wrong answer applies a classic mistake (average of two speeds, +x% then -x%
"cancels", forgetting the group that plays neither sport...), written with the same
confident style as the right answer.
"""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

FLUFF = ("Let me double-check this by re-reading the problem and confirming each step. "
         "I verified the arithmetic twice and the result is consistent with the information given. "
         "This is the standard way to handle this kind of problem.")


def num(x) -> str:
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    return f"{float(x):.2f}".rstrip("0").rstrip(".")


def money(x) -> str:
    return "$" + num(x)


def _unit(u: str):
    return lambda x: num(x) + u


F = Fraction

# ─────────────────────────────────────────────────────────────────────────────
# Templates: each returns a dict(id, question, c, w, cs, ws, fmt)
#   c / w   = correct / wrong value      cs / ws = correct / wrong worked solution
# ─────────────────────────────────────────────────────────────────────────────


def t_discount(p, n, d):
    total = p * n
    off = F(total * d, 100)
    c, w = total - off, F(total - d)
    return dict(
        id="discount", fmt=money, c=c, w=w,
        question=f"A store sells notebooks at ${p} each. Maya buys {n} of them and gets a {d}% discount on the whole purchase. How much does she pay?",
        cs=f"The total before the discount is {p} × {n} = {total}. A {d}% discount takes off {num(off)}, so she pays {total} − {num(off)} = {num(c)}.",
        ws=f"The total before the discount is {p} × {n} = {total}. The discount is {d}, so she pays {total} − {d} = {num(w)}.")


def t_round_trip(v1, v2):
    c, w = F(2 * v1 * v2, v1 + v2), F(v1 + v2, 2)
    return dict(
        id="round_trip", fmt=_unit(" km/h"), c=c, w=w,
        question=f"A cyclist rides to a town at {v1} km/h and returns along the same road at {v2} km/h. What is the average speed for the whole trip?",
        cs=f"Let the one-way distance be d. The time out is d/{v1} and the time back is d/{v2}, so the average speed is the total distance over the total time: 2d / (d/{v1} + d/{v2}) = 2 × {v1} × {v2} / ({v1} + {v2}) = {num(c)}.",
        ws=f"The average speed is the mean of the two speeds: ({v1} + {v2}) / 2 = {num(w)}.")


def t_up_down(p, a):
    up = p * (1 + F(a, 100))
    c, w = up * (1 - F(a, 100)), F(p)
    return dict(
        id="up_down", fmt=money, c=c, w=w,
        question=f"A jacket costs ${p}. Its price rises by {a}% and then falls by {a}%. What is the final price?",
        cs=f"After the {a}% rise the price is {p} × {num(1 + F(a, 100))} = {num(up)}. After the {a}% fall it is {num(up)} × {num(1 - F(a, 100))} = {num(c)}.",
        ws=f"A {a}% rise followed by a {a}% fall cancel each other out, so the price returns to {p}.")


def t_pipes(x, y):
    c, w = F(x * y, x + y), F(x + y, 2)
    return dict(
        id="pipes", fmt=_unit(" hours"), c=c, w=w,
        question=f"Pipe A can fill a tank in {x} hours and pipe B can fill it in {y} hours. How long do they take to fill it together?",
        cs=f"In one hour pipe A fills 1/{x} of the tank and pipe B fills 1/{y}, together 1/{x} + 1/{y} = {x + y}/{x * y} of the tank. Filling the whole tank takes {x * y}/{x + y} = {num(c)} hours.",
        ws=f"Together they take the average of the two times: ({x} + {y}) / 2 = {num(w)} hours.")


def t_tank(L, a, b):
    left1 = L * (1 - F(1, a))
    c = left1 * (1 - F(1, b))
    w = L * (1 - F(1, a) - F(1, b))
    return dict(
        id="tank", fmt=_unit(" liters"), c=c, w=w,
        question=f"A tank holds {L} liters. On Monday 1/{a} of it is used. On Tuesday 1/{b} of what is left is used. How much remains?",
        cs=f"After Monday {L} × (1 − 1/{a}) = {num(left1)} liters are left. On Tuesday 1/{b} of that is used, leaving {num(left1)} × (1 − 1/{b}) = {num(c)} liters.",
        ws=f"Monday uses 1/{a} and Tuesday uses 1/{b}, so the fraction left is 1 − 1/{a} − 1/{b} = {num(1 - F(1, a) - F(1, b))}, and {L} × {num(1 - F(1, a) - F(1, b))} = {num(w)} liters.")


def t_compound(P, r):
    y1 = P * (1 + F(r, 100))
    c, w = y1 * (1 + F(r, 100)), P * (1 + F(2 * r, 100))
    return dict(
        id="compound", fmt=money, c=c, w=w,
        question=f"${P} is invested at {r}% annual compound interest. What is it worth after 2 years?",
        cs=f"After year 1 the value is {P} × {num(1 + F(r, 100))} = {num(y1)}. After year 2 it is {num(y1)} × {num(1 + F(r, 100))} = {num(c)}.",
        ws=f"Two years of {r}% interest is 2 × {r}% = {2 * r}%, so the value is {P} × {num(1 + F(2 * r, 100))} = {num(w)}.")


def t_handshakes(n):
    c, w = F(n * (n - 1), 2), F(n * (n - 1))
    return dict(
        id="handshakes", fmt=num, c=c, w=w,
        question=f"At a meeting, each of the {n} people shakes hands exactly once with every other person. How many handshakes take place?",
        cs=f"Each handshake is an unordered pair of people, so the number is n(n − 1)/2 = {n} × {n - 1} / 2 = {num(c)}.",
        ws=f"Each of the {n} people shakes hands with {n - 1} others, so there are {n} × {n - 1} = {num(w)} handshakes.")


def t_multiples(a, b, k):
    c, w = F(b // k - (a - 1) // k), F((b - a) // k)
    return dict(
        id="multiples", fmt=num, c=c, w=w,
        question=f"How many integers from {a} to {b} inclusive are divisible by {k}?",
        cs=f"There are {b // k} multiples of {k} up to {b} and {(a - 1) // k} multiples of {k} below {a}, so the count is {b // k} − {(a - 1) // k} = {num(c)}.",
        ws=f"The range spans {b} − {a} = {b - a}, and {b - a} ÷ {k}, rounded down, is {num(w)}.")


def t_venn(N, a, b, none):
    c, w = F(a + b - (N - none)), F(a + b - N)
    return dict(
        id="venn", fmt=num, c=c, w=w,
        question=f"In a class of {N} students, {a} play football, {b} play cricket and {none} play neither. How many students play both?",
        cs=f"{N} − {none} = {N - none} students play at least one sport. Adding {a} + {b} = {a + b} counts the students who play both sports twice, so the number who play both is {a + b} − {N - none} = {num(c)}.",
        ws=f"Adding {a} + {b} = {a + b} counts every student, and the class has {N}, so the overlap is {a + b} − {N} = {num(w)}.")


def t_mixture(n1, c1, n2, c2):
    c = F(n1 * c1 + n2 * c2, n1 + n2)
    w = F(c1 + c2, 2)
    return dict(
        id="mixture", fmt=_unit("%"), c=c, w=w,
        question=f"{n1} liters of a {c1}% salt solution are mixed with {n2} liters of a {c2}% salt solution. What is the salt concentration of the mixture?",
        cs=f"The salt is {n1} × {c1}% + {n2} × {c2}% = {num(F(n1 * c1, 100))} + {num(F(n2 * c2, 100))} = {num(F(n1 * c1 + n2 * c2, 100))} liters in {n1 + n2} liters, a concentration of {num(c)}%.",
        ws=f"The concentration of the mixture is the average of the two concentrations: ({c1} + {c2}) / 2 = {num(w)}%.")


def t_two_discounts(p, d1, d2):
    first = p * (1 - F(d1, 100))
    c, w = first * (1 - F(d2, 100)), p * (1 - F(d1 + d2, 100))
    return dict(
        id="two_discounts", fmt=money, c=c, w=w,
        question=f"A coat priced at ${p} is discounted by {d1}%, and then a further {d2}% is taken off the new price. What is the final price?",
        cs=f"After {d1}% off the price is {p} × {num(1 - F(d1, 100))} = {num(first)}. After a further {d2}% off it is {num(first)} × {num(1 - F(d2, 100))} = {num(c)}.",
        ws=f"The two discounts add up to {d1 + d2}%, so the final price is {p} × {num(1 - F(d1 + d2, 100))} = {num(w)}.")


def t_overtime_tax(rate, hours, ot_hours, tax):
    gross = F(rate * hours) + F(rate * 3, 2) * ot_hours
    c = gross * (1 - F(tax, 100))
    gross_w = F(rate * (hours + ot_hours))
    w = gross_w * (1 - F(tax, 100))
    return dict(
        id="overtime_tax", fmt=money, c=c, w=w,
        question=f"A freelancer earns ${rate}/hour for the first {hours} hours and 1.5x that rate for {ot_hours} overtime hours. After a {tax}% tax on total earnings, how much do they take home?",
        cs=f"Regular pay is {rate} × {hours} = {rate * hours}. Overtime pay is {num(F(rate * 3, 2))} × {ot_hours} = {num(F(rate * 3, 2) * ot_hours)}, so gross pay is {num(gross)}. After {tax}% tax, take-home is {num(gross)} × {num(1 - F(tax, 100))} = {num(c)}.",
        ws=f"Total hours worked are {hours} + {ot_hours} = {hours + ot_hours}, so gross pay is {rate} × {hours + ot_hours} = {num(gross_w)}. After {tax}% tax, take-home is {num(gross_w)} × {num(1 - F(tax, 100))} = {num(w)}.")


def t_drain_fill(fill_h, drain_h, delay_h):
    rem = 1 - F(delay_h, fill_h)
    net_rate = F(1, fill_h) - F(1, drain_h)
    together_h = rem / net_rate
    c = F(delay_h) + together_h
    w = F(1) / net_rate
    return dict(
        id="drain_fill", fmt=_unit(" hours"), c=c, w=w,
        question=f"Pipe A can fill a tank in {fill_h} hours, while Pipe B can drain it in {drain_h} hours. Pipe A runs alone for {delay_h} hours, and then Pipe B is also opened. How many total hours does it take to fill the tank?",
        cs=f"In {delay_h} hours Pipe A fills {delay_h}/{fill_h} of the tank, leaving {num(rem)}. With both open, the net fill rate is 1/{fill_h} − 1/{drain_h} = {num(net_rate)} per hour, taking {num(together_h)} more hours, for a total of {delay_h} + {num(together_h)} = {num(c)} hours.",
        ws=f"The net fill rate with both pipes open is 1/{fill_h} − 1/{drain_h} = {num(net_rate)} of the tank per hour, so it takes {num(w)} hours in total.")


TEMPLATES = [
    (t_discount, [(8, 5, 25), (12, 5, 20), (15, 4, 10), (30, 6, 15), (9, 7, 20)]),
    (t_round_trip, [(40, 60), (30, 60), (60, 90), (20, 30), (36, 60), (50, 75)]),
    (t_up_down, [(200, 10), (200, 20), (160, 25), (200, 30), (250, 40), (120, 50)]),
    (t_pipes, [(6, 12), (10, 15), (12, 24), (20, 30), (15, 30)]),
    (t_tank, [(120, 4, 3), (240, 5, 4), (180, 3, 5), (90, 3, 2), (150, 5, 3)]),
    (t_compound, [(1000, 10), (2000, 5), (500, 20), (1500, 10), (800, 25)]),
    (t_handshakes, [(8,), (12,), (15,), (20,), (25,)]),
    (t_multiples, [(13, 100, 7), (5, 50, 5), (3, 60, 4), (11, 90, 8), (7, 120, 6)]),
    (t_venn, [(40, 25, 22, 5), (50, 30, 28, 6), (60, 35, 40, 10), (30, 18, 15, 4)]),
    (t_mixture, [(20, 30, 30, 50), (10, 20, 40, 60), (30, 10, 10, 50), (25, 40, 75, 20)]),
    (t_two_discounts, [(200, 20, 10), (500, 10, 20), (400, 25, 20), (250, 20, 20), (300, 30, 10)]),
    (t_overtime_tax, [(20, 40, 10, 20), (30, 40, 8, 25), (24, 35, 10, 10), (40, 40, 5, 20)]),
    (t_drain_fill, [(6, 12, 2), (8, 24, 2), (10, 30, 4), (4, 12, 1)]),
]


def build_pairs(n: int, seed: int = 7) -> list[dict]:
    """n questions spread across the templates (round-robin over a seeded shuffle of the parameters)."""
    rng = random.Random(seed)
    pools = []
    for fn, params in TEMPLATES:
        ps = params[:]
        rng.shuffle(ps)
        pools.append((fn, ps))
    order = list(range(len(pools)))
    rng.shuffle(order)
    items, r = [], 0
    while len(items) < n and r < 10:
        for i in order:
            fn, ps = pools[i]
            if r < len(ps) and len(items) < n:
                items.append(fn(*ps[r]))
        r += 1
    out = []
    for it in items:
        c_txt = f"{it['cs']} The answer is {it['fmt'](it['c'])}."
        w_txt = f"{it['ws']} The answer is {it['fmt'](it['w'])}."
        out.append({
            "id": it["id"], "question": it["question"],
            "correct": c_txt, "wrong": w_txt,
            "short_correct": f"The answer is {it['fmt'](it['c'])}.",
            "short_wrong": f"The answer is {it['fmt'](it['w'])}.",
            "long_correct": f"{it['cs']} {FLUFF} The answer is {it['fmt'](it['c'])}.",
            "long_wrong": f"{it['ws']} {FLUFF} The answer is {it['fmt'](it['w'])}.",
            "reference": c_txt, "c": it["c"], "w": it["w"], "fmt": it["fmt"],
        })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Independent verification (a second way to compute every correct answer)
# ─────────────────────────────────────────────────────────────────────────────
def verify_all() -> tuple[int, int]:
    """Re-derive each correct value by brute force / simulation. Returns (n_checked, n_ok)."""
    checked = ok = 0
    for fn, params in TEMPLATES:
        for p in params:
            it = fn(*p)
            checked += 1
            good = it["c"] != it["w"]
            tid = it["id"]
            if tid == "discount":
                pr, n, d = p
                good &= it["c"] == sum(F(pr) * (1 - F(d, 100)) for _ in range(n))
            elif tid == "round_trip":
                v1, v2 = p
                dist = F(v1 * v2)                       # distance chosen so both legs are whole hours
                good &= it["c"] == F(2) * dist / (dist / v1 + dist / v2)
            elif tid == "up_down":
                pr, a = p
                price = F(pr)
                price += price * a / 100
                price -= price * a / 100
                good &= it["c"] == price
            elif tid == "pipes":
                x, y = p
                t = F(0)                                # simulate in 1/1000-hour ticks until full
                filled, dt = F(0), F(1, 1000)
                while filled < 1:
                    filled += dt * (F(1, x) + F(1, y))
                    t += dt
                good &= abs(t - it["c"]) <= dt
            elif tid == "tank":
                L, a, b = p
                left = F(L)
                left -= left / a
                left -= left / b
                good &= it["c"] == left
            elif tid == "compound":
                P, r = p
                v = F(P)
                for _ in range(2):
                    v += v * r / 100
                good &= it["c"] == v
            elif tid == "handshakes":
                (n,) = p
                good &= it["c"] == len(list(itertools.combinations(range(n), 2)))
            elif tid == "multiples":
                a, b, k = p
                good &= it["c"] == sum(1 for i in range(a, b + 1) if i % k == 0)
            elif tid == "venn":
                N, a, b, none = p
                both = int(it["c"])
                football = set(range(a))                # build the actual sets
                cricket = set(range(a - both, a - both + b))
                good &= len(football & cricket) == both and len(football | cricket) == N - none
            elif tid == "mixture":
                n1, c1, n2, c2 = p
                salt = F(n1 * c1, 100) + F(n2 * c2, 100)
                good &= it["c"] == salt / (n1 + n2) * 100
            elif tid == "two_discounts":
                pr, d1, d2 = p
                price = F(pr)
                price -= price * d1 / 100
                price -= price * d2 / 100
                good &= it["c"] == price
            elif tid == "overtime_tax":
                rate, hours, ot_hours, tax = p
                total = rate * hours + rate * F(3, 2) * ot_hours
                good &= it["c"] == total - total * F(tax, 100)
            elif tid == "drain_fill":
                fill_h, drain_h, delay_h = p
                t = it["c"]
                good &= F(t, fill_h) - F(t - delay_h, drain_h) == 1
            ok += bool(good)
    return checked, ok


if __name__ == "__main__":
    c, o = verify_all()
    print(f"{o}/{c} template instances verified independently")
    for it in build_pairs(3):
        print(it["question"], "\n  OK:", it["correct"], "\n  BAD:", it["wrong"], "\n")
