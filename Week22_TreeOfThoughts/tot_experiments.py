#!/usr/bin/env python3
"""Week 22 | ResearchRebuilt — Tree of Thoughts: Game of 24 experiments.

Paper: Yao et al. (2023), "Tree of Thoughts: Deliberate Problem Solving with Large
Language Models", NeurIPS 2023. arxiv: 2305.10601

Five methods on the SAME hard Game of 24 hands, every answer checked by exact
arithmetic in code (no LLM judge):
  IO          one direct answer                         (1 request)
  CoT         one answer with 3 intermediate steps      (1 request)
  CoT-SC      k sampled CoT answers, majority vote      (k requests)   + "best of k"
  ToT b=1     propose -> value -> keep best 1, 3 steps  (greedy, no backtracking)
  ToT b=5     propose -> value -> keep best 5, 3 steps  (the paper's setting)

How ToT works here (Section 4.1 of the paper):
  1. PROPOSE: from the numbers left, the model lists possible next equations.
  2. VALUE:   the model rates each resulting state sure / likely / impossible.
  3. SELECT:  keep the b best states, repeat. After 3 steps, ask for the final
              expression from each surviving path and have the model judge it.

Differences from the paper (all deliberate, to fit free API limits):
  - Test hands: a seeded sample of the 170 hands that have exactly ONE solution (the paper uses
    4nums.com games 901-1,000, which are not available offline). TOT_SET=fraction switches to
    the 16 hands whose only solutions need fractions: the extreme end.
  - Value samples per state: 1 (paper: 3). CoT-SC uses k=5 (paper: 100).
  - At most 10 proposed steps are kept per state; states with the same remaining
    numbers are merged; a one-number state is kept only if it says 24 (a one-number
    state that is not 24 is dead by definition).
  - The model is whichever one your key gives access to, not GPT-4.

Robustness: every model call is cached on disk (.tot_cache.json), so a rate limit or
crash never loses finished work. Run it again and it resumes.

Environment knobs (all optional):
  TOT_PROVIDER       "gemini" (default) or "groq"
  GEMINI_API_KEY     Google AI Studio key (GOOGLE_API_KEY also accepted)
  GEMINI_MODEL       force one Gemini model          GROQ_MODEL   force one Groq model
  TOT_QUICK=1        smaller run: 6 hands, k=3
  TOT_SET            "unique" (default, 170-hand pool) or "fraction" (16 hardest hands)
  TOT_PROBLEMS       hands to test                   (default 10; max 16 for "fraction")
  TOT_SC_K           CoT-SC samples                  (default 5)
  TOT_B              breadth of the big ToT          (default 5)
  TOT_VALUE_N        value samples per state         (default 1; the paper uses 3)
  TOT_MAX_CAND       proposed steps kept per state   (default 10)
  TOT_WORKERS        parallel requests               (default 4)
  TOT_NOCACHE=1      ignore the on-disk cache
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from colorama import Fore, Style, init
from dotenv import load_dotenv

import tot_core as C

init(autoreset=True)
load_dotenv()

H = Fore.CYAN + Style.BRIGHT
L = Fore.YELLOW + Style.BRIGHT
G = Fore.GREEN + Style.BRIGHT
R = Fore.RED + Style.BRIGHT
D = Style.DIM
X = Style.RESET_ALL

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
PROVIDER = os.getenv("TOT_PROVIDER", "gemini" if os.getenv("GEMINI_API_KEY") else "groq").strip().lower()
if PROVIDER not in ("groq", "gemini"):
    raise SystemExit(f"TOT_PROVIDER must be 'groq' or 'gemini', got {PROVIDER!r}")

QUICK = os.getenv("TOT_QUICK") == "1"
SET = os.getenv("TOT_SET", "unique").strip().lower()
if SET not in ("unique", "fraction"):
    raise SystemExit("TOT_SET must be 'unique' or 'fraction'")
N_PROBLEMS = min(int(os.getenv("TOT_PROBLEMS", "6" if QUICK else "10")), 16 if SET == "fraction" else 40)
SC_K = int(os.getenv("TOT_SC_K", "3" if QUICK else "5"))
BIG_B = int(os.getenv("TOT_B", "5"))
VALUE_N = int(os.getenv("TOT_VALUE_N", "1"))
MAX_CAND = int(os.getenv("TOT_MAX_CAND", "10"))
WORKERS = int(os.getenv("TOT_WORKERS", "1"))
TEMP = 0.7                                   # the paper samples at 0.7
SEED = 7
CEILING = 0.90
MAX_ATTEMPTS = 20

GROQ_CANDIDATES = [
    "llama-3.1-8b-instant", "llama3-8b-8192", "gemma2-9b-it", "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct", "qwen/qwen3-32b",
    "openai/gpt-oss-20b", "openai/gpt-oss-120b",
]
GEMINI_FALLBACK = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash",
                   "gemini-3.6-flash", "gemma-4-26b-a4b-it", "gemma-4-31b-it"]
NON_CHAT = ("whisper", "guard", "tts", "orpheus", "playai", "allam", "compound")
GEMINI_SKIP = ("image", "tts", "embed", "aqa", "live", "audio", "robotics", "computer-use",
               "learnlm", "imagen", "veo", "native", "vision", "thinking", "-exp", "antigravity",
               "deep-research", "transcribe", "banana", "omni", "lyria", "customtools",
               "-pro", "argon", "carbon", "helium", "hydrogen", "neon", "-latest", "preview")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
MODEL = ""
MODEL_KEY = "__model__" if PROVIDER == "groq" else "__model_gemini__"
EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")          # gpt-oss only

CACHE_PATH = Path(__file__).resolve().parent / ".tot_cache.json"
USE_CACHE = os.getenv("TOT_NOCACHE") != "1"
_cache: dict | None = None
_client = None
_lock = threading.RLock()
_hits = 0
_calls = 0
_method_keys: set | None = None      # unique prompts used by the method currently running


class ModelUnavailable(RuntimeError):
    """Permanent error (404 / 401 / 403 / 400): retrying will not help."""


class DailyLimit(RuntimeError):
    """A daily (or very long) rate limit: waiting inside this run will not help."""


# ─────────────────────────────────────────────────────────────────────────────
# API helper: disk cache, retries, Gemini + Groq
# ─────────────────────────────────────────────────────────────────────────────
def parse_duration(msg: str) -> float | None:
    """'try again in 7m12.4s' / '850ms' / Gemini retryDelay '34s' -> seconds."""
    m = re.search(r"try again in ((?:[\d.]+(?:ms|h|m|s))+)", msg)
    if not m:
        m = re.search(r'retryDelay"?\s*[:=]\s*"?((?:[\d.]+(?:ms|h|m|s))+)', msg)
    if not m:
        return None
    total = 0.0
    for val, unit in re.findall(r"([\d.]+)(ms|h|m|s)", m.group(1)):
        total += float(val) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


def _load_cache() -> dict:
    global _cache
    with _lock:
        if _cache is None:
            try:
                _cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if USE_CACHE else {}
            except Exception:
                _cache = {}
        return _cache


def _save_cache() -> None:
    if USE_CACHE:
        with _lock:
            try:
                CACHE_PATH.write_text(json.dumps(_cache), encoding="utf-8")
            except Exception:
                pass


class GeminiError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(body)
        self.status_code = status


def _gemini_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY in your .env (free key: https://aistudio.google.com/apikey).")
    return key


def _gemini_http(method: str, path: str, body: dict | None = None) -> dict:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(
        f"{GEMINI_URL}/{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"x-goog-api-key": _gemini_key(), "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise GeminiError(e.code, e.read().decode(errors="replace")) from None


def _gemini_generate(system: str, user: str, budget: int, temperature: float) -> str:
    m = MODEL.removeprefix("models/")
    gen = {"temperature": temperature, "maxOutputTokens": budget}
    if "2.5-flash" in m:
        gen["thinkingConfig"] = {"thinkingBudget": 0}
    body = {"contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": gen}
    if m.startswith("gemma"):          # Gemma has no system-instruction slot
        body["contents"][0]["parts"][0]["text"] = f"{system}\n\n{user}"
    else:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    try:
        data = _gemini_http("POST", f"models/{m}:generateContent", body)
    except GeminiError as e:
        low = e.args[0].lower()
        if e.status_code in (401, 403, 404) or e.status_code == 400:
            raise ModelUnavailable(f"{MODEL}: HTTP {e.status_code}: {e.args[0][:300]}") from e
        if e.status_code == 429 and ("perday" in low.replace("_", "").replace(" ", "") or "per day" in low):
            raise DailyLimit(f"Gemini daily quota reached for {MODEL}. {e.args[0][:420]}") from e
        raise
    cands = data.get("candidates") or []
    parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


def get_client():
    global _client
    if _client is None:
        from groq import Groq
        _client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _client


def call(system: str, user: str, max_tokens: int = 500, temperature: float = TEMP, tag: int = 0) -> str:
    """One model call: cached on disk, retries busy/rate-limited servers, fails fast on permanent errors."""
    global _hits, _calls
    key = hashlib.sha1(f"{PROVIDER}|{MODEL}|{system}|{user}|{max_tokens}|{temperature}|{tag}".encode()).hexdigest()
    with _lock:
        cache = _load_cache()
        if key in cache:
            _hits += 1
            return cache[key]
        _calls += 1
    kwargs = {}
    if PROVIDER == "groq" and "gpt-oss" in MODEL and EFFORT:
        kwargs["reasoning_effort"] = EFFORT
    budget = max_tokens
    last_why = "empty reply"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            if PROVIDER == "gemini":
                text = _gemini_generate(system, user, budget, temperature)
            else:
                resp = get_client().chat.completions.create(
                    model=MODEL, messages=[{"role": "system", "content": system},
                                           {"role": "user", "content": user}],
                    temperature=temperature, max_tokens=budget, **kwargs)
                text = (resp.choices[0].message.content or "").strip()
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            if "<think>" in text:
                text = ""
            if text:
                with _lock:
                    cache[key] = text
                _save_cache()
                return text
            budget = min(budget * 2, 4000)           # reasoning ate the budget
        except (ModelUnavailable, DailyLimit):
            raise
        except Exception as exc:
            name = type(exc).__name__
            msg = str(exc)
            if name in ("NotFoundError", "PermissionDeniedError", "AuthenticationError"):
                raise ModelUnavailable(f"{MODEL}: {name}: {msg[:300]}") from exc
            hint = parse_duration(msg)
            low = msg.lower()
            if "per day" in low or "tokens per day" in low or (hint is not None and hint > 180):
                wait_txt = f" (resets in about {hint / 60:.0f} min)" if hint else ""
                raise DailyLimit(f"Rate limit that will not clear within this run{wait_txt}. {msg[:420]}") from exc
            code = getattr(exc, "status_code", "")
            if code in (500, 502, 503, 504):
                wait = 3 + random.random() * 3
            else:
                wait = (hint if hint is not None else 8 * attempt) + 1
            why = msg
            try:
                why = json.loads(msg)["error"]["message"]
            except Exception:
                pass
            last_why = f"{name} {code}: {' '.join(str(why).split())[:220]}"
            print(f"  {D}[retry {attempt}/{MAX_ATTEMPTS} {name} {code}; {wait:.0f}s] {last_why[:120]}{X}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"{PROVIDER} call failed after {MAX_ATTEMPTS} attempts. Last error: {last_why}")


def resolve_model() -> None:
    """Pick the model: forced one, else the smallest your key can use; resume the cached one first."""
    global MODEL
    forced = os.getenv("GEMINI_MODEL" if PROVIDER == "gemini" else "GROQ_MODEL")
    saved = None
    if forced:
        candidates = [forced]
    else:
        try:
            if PROVIDER == "gemini":
                data = _gemini_http("GET", "models?pageSize=200")
                ids = [m["name"].removeprefix("models/") for m in data.get("models", [])
                       if "generateContent" in m.get("supportedGenerationMethods", [])
                       and not any(t in m["name"] for t in GEMINI_SKIP)]
            else:
                ids = [m.id for m in get_client().models.list().data]
        except SystemExit:
            raise
        except Exception as exc:
            ids = []
            print(f"{D}(could not list models: {type(exc).__name__}; probing defaults){X}")
        chat = [i for i in ids if not any(s in i for s in NON_CHAT)]
        if chat:
            print(f"{D}Chat models your key can access: {', '.join(sorted(chat))}{X}")
        if PROVIDER == "gemini":
            rank = lambda m: (0 if m.startswith("gemma") else 1 if "lite" in m else 2, m)
            candidates = sorted(chat, key=rank) if chat else GEMINI_FALLBACK
        elif chat:
            weak = [m for m in GROQ_CANDIDATES if m in chat and not m.startswith("openai/gpt-oss")]
            extras = [m for m in sorted(chat) if m not in GROQ_CANDIDATES]
            strong = [m for m in GROQ_CANDIDATES if m in chat and m.startswith("openai/gpt-oss")]
            candidates = strong + weak + extras
        else:
            candidates = GROQ_CANDIDATES
        saved = _load_cache().get(MODEL_KEY)
        if saved in candidates:
            candidates = [saved] + [m for m in candidates if m != saved]
        else:
            saved = None
    limited: DailyLimit | None = None
    for m in candidates:
        MODEL = m
        try:
            call("You are a test.", "Reply with the single word OK.", max_tokens=200, temperature=0.0)
            with _lock:
                _load_cache()[MODEL_KEY] = m
            _save_cache()
            print(f"{D}Using model: {MODEL}{X}")
            return
        except ModelUnavailable as exc:
            print(f"{R}Model unavailable, trying next:{X} {str(exc)[:120]}")
        except DailyLimit as exc:
            limited = exc
            if m == saved:
                raise
            print(f"{R}Rate limit on {m}; trying the next model (limits are per model).{X}")
    if limited:
        raise limited
    raise SystemExit(f"No usable {PROVIDER} model found. Set "
                     f"{'GEMINI_MODEL' if PROVIDER == 'gemini' else 'GROQ_MODEL'} and check the key in .env.")


def pmap(fn, items):
    items = list(items)
    if WORKERS <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(fn, items))


# ─────────────────────────────────────────────────────────────────────────────
# Prompts (same format as the paper: few-shot, 'left:' bookkeeping, sure/likely/impossible)
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM = ("You solve the Game of 24: use + - * / and each input number exactly once to make 24. "
          "Follow the format of the examples exactly and reply with only what the format asks for.")

IO_PROMPT = """Use the numbers and basic arithmetic operations (+ - * /) to obtain 24. Give one answer.
Input: 4 4 6 8
Answer: (4 + 8) * (6 - 4) = 24
Input: 2 9 10 12
Answer: 2 * 12 * (10 - 9) = 24
Input: 1 4 8 8
Answer: (8 / 4 + 1) * 8 = 24
Input: {x}
Answer:"""

COT_PREFIX = """Use the numbers and basic arithmetic operations (+ - * /) to obtain 24. Each step, pick two of the remaining numbers and combine them.
Input: 4 4 6 8
Steps:
4 + 8 = 12 (left: 4 6 12)
6 - 4 = 2 (left: 2 12)
2 * 12 = 24 (left: 24)
Answer: (6 - 4) * (4 + 8) = 24
Input: 2 9 10 12
Steps:
10 - 9 = 1 (left: 1 2 12)
2 * 12 = 24 (left: 1 24)
1 * 24 = 24 (left: 24)
Answer: (10 - 9) * 2 * 12 = 24
Input: 1 4 8 8
Steps:
8 / 4 = 2 (left: 1 2 8)
1 + 2 = 3 (left: 3 8)
3 * 8 = 24 (left: 24)
Answer: (8 / 4 + 1) * 8 = 24
"""

PROPOSE_PROMPT = """Input: 2 8 8 14
Possible next steps:
2 + 8 = 10 (left: 8 10 14)
8 / 2 = 4 (left: 4 8 14)
14 + 2 = 16 (left: 8 8 16)
2 * 8 = 16 (left: 8 14 16)
8 - 2 = 6 (left: 6 8 14)
14 - 8 = 6 (left: 2 6 8)
14 / 2 = 7 (left: 7 8 8)
14 - 2 = 12 (left: 8 8 12)
Input: 3 6 8
Possible next steps:
3 + 6 = 9 (left: 8 9)
8 - 3 = 5 (left: 5 6)
6 * 8 = 48 (left: 3 48)
6 / 3 = 2 (left: 2 8)
8 - 6 = 2 (left: 2 3)
Input: 6 12
Possible next steps:
6 + 12 = 18 (left: 18)
12 - 6 = 6 (left: 6)
6 * 12 = 72 (left: 72)
12 / 6 = 2 (left: 2)
Input: {x}
Possible next steps:"""

VALUE_PROMPT = """Evaluate if the given numbers can reach 24 using + - * / with each number used exactly once (sure/likely/impossible)
6 18
6 + 18 = 24
sure
11 12
11 + 12 = 23
12 - 11 = 1
11 * 12 = 132
11 / 12 = 0.92
impossible
2 3 4
2 * 3 * 4 = 24
sure
4 9 11
4 + 9 + 11 = 24
sure
3 5 9
3 + 5 + 9 = 17
(9 - 5) * 3 = 12
I cannot obtain 24 right now, but the numbers are within a reasonable range
likely
2 5 7
2 + 5 + 7 = 14
(7 - 5) * 2 = 4
I cannot obtain 24 right now, but the numbers are within a reasonable range
likely
10 10 11
10 + 10 + 11 = 31
(11 - 10) * 10 = 10
10 10 11 are all too big
impossible
1 3 3
1 * 3 * 3 = 9
(1 + 3) * 3 = 12
1 3 3 are all too small
impossible
{x}"""

JUDGE_PROMPT = """Given an input and an answer, give a judgement (sure/impossible) if the answer is correct, i.e. it uses each input number exactly once and no other numbers, and reaches 24.
Input: 4 4 6 8
Answer: (4 + 8) * (6 - 4) = 24
Judge:
sure
Input: 2 9 10 12
Answer: 2 * 12 * (10 - 9) = 24
Judge:
sure
Input: 1 4 8 8
Answer: (8 / 4 + 1) * 8 = 24
Judge:
sure
Input: 4 4 6 8
Answer: (4 + 8) * 6 - 4 = 24
Judge:
impossible
Input: 2 9 10 12
Answer: 2 * (12 - 10) = 24
Judge:
impossible
Input: 1 4 8 8
Answer: (8 + 8) * (4 - 1) = 24
Judge:
impossible
Input: {x}
Answer: {a}
Judge:"""

VALUE_SCORE = {"sure": 20.0, "likely": 1.0, "maybe": 1.0, "impossible": 0.001}


def hand_str(nums) -> str:
    return " ".join(C.fmt(Fraction(n)) for n in nums)


def ask(prompt: str, max_tokens: int = 500, tag: int = 0) -> str:
    with _lock:
        if _method_keys is not None:
            _method_keys.add((prompt, max_tokens, tag))
    return call(SYSTEM, prompt, max_tokens=max_tokens, temperature=TEMP, tag=tag)


# ─────────────────────────────────────────────────────────────────────────────
# Parsing model output
# ─────────────────────────────────────────────────────────────────────────────
STEP_RE = re.compile(r"^\W*(?:\d+[.)]\s*)?(.+?)\s*=\s*(\S+?)\s*\(left:\s*([^)]*)\)", re.I)
FIRST_RE = re.compile(r"^\W*(?:\d+[.)]\s*)?(-?[\d./]+)\s*([+\-*/×÷])\s*(-?[\d./]+)\s*=\s*(-?[\d./]+)\s*"
                      r"\(left:\s*([^)]*)\)", re.I)


def to_frac(tok: str) -> Fraction | None:
    try:
        return Fraction(tok.strip().replace("−", "-"))
    except (ValueError, ZeroDivisionError):
        return None


def parse_left(s: str) -> tuple | None:
    toks = [t for t in re.split(r"[\s,]+", s.strip()) if t]
    vals = [to_frac(t) for t in toks]
    if not vals or any(v is None for v in vals):
        return None
    return tuple(sorted(vals))


def parse_steps(text: str, expect: int) -> list[tuple[str, tuple]]:
    """Lines 'a op b = c (left: ...)' -> (line, sorted left numbers). Format-checked, arithmetic NOT checked."""
    out, seen = [], set()
    for ln in text.splitlines():
        m = STEP_RE.match(ln.strip())
        if not m:
            continue
        left = parse_left(m.group(3))
        if left is None or len(left) != expect:
            continue
        line = f"{m.group(1).strip()} = {m.group(2).strip()} (left: {' '.join(C.fmt(v) for v in left)})"
        if line not in seen:
            seen.add(line)
            out.append((line, left))
    return out


def apply_op(a: Fraction, op: str, b: Fraction) -> Fraction | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op in ("*", "×"):
        return a * b
    if op in ("/", "÷"):
        return a / b if b != 0 else None
    return None


def step_status(prev: tuple, text_line: str) -> str:
    """For a first/next step written as 'a op b = c (left: ...)', is it a legal step from `prev`?
    Returns 'unparsable' | 'invalid' | 'dead' | 'viable'."""
    m = FIRST_RE.match(text_line.strip())
    if not m:
        return "unparsable"
    a, b, c, left = to_frac(m.group(1)), to_frac(m.group(3)), to_frac(m.group(4)), parse_left(m.group(5))
    if None in (a, b, c) or left is None:
        return "unparsable"
    rest = list(prev)
    try:
        rest.remove(a)
        rest.remove(b)
    except ValueError:
        return "invalid"
    if apply_op(a, m.group(2), b) != c or tuple(sorted(rest + [c])) != left:
        return "invalid"
    return "viable" if C.reachable(left) else "dead"


def first_step_class(text: str, nums) -> str:
    prev = tuple(sorted(Fraction(n) for n in nums))
    for ln in text.splitlines():
        if "(left" in ln.lower():
            return step_status(prev, ln)
    return "unparsable"


def parse_label(text: str) -> str:
    hits = re.findall(r"\b(sure|likely|maybe|impossible)\b", text.lower())
    return hits[-1] if hits else "impossible"


# ─────────────────────────────────────────────────────────────────────────────
# The five methods
# ─────────────────────────────────────────────────────────────────────────────
def run_io(nums) -> tuple[bool, str]:
    out = ask(IO_PROMPT.format(x=hand_str(nums)), max_tokens=200)
    return C.check_answer(out, nums)[0], out


def cot_samples(nums, k: int) -> list[str]:
    prompt = COT_PREFIX + f"Input: {hand_str(nums)}\nSteps:"
    return pmap(lambda i: ask(prompt, max_tokens=500, tag=i), range(k))


def majority(outs: list[str], nums) -> bool:
    """CoT-SC: majority vote over the answer expressions (ties: earliest sample). Scored exactly."""
    votes = Counter()
    for o in outs:
        _, norm = C.check_answer(o, nums)
        if norm:
            votes[norm] += 1
    if not votes:
        return False
    best = max(votes.values())
    winner = next(e for e in votes if votes[e] == best)
    return C.check_answer(f"Answer: {winner}", nums)[0]


VALUE_LOG: list[tuple[int, str, bool]] = []      # (numbers left, LLM label, truly reachable)
_value_seen: set = set()


def value_state(left: tuple) -> float:
    key = " ".join(C.fmt(v) for v in left)
    total = 0.0
    for i in range(VALUE_N):
        label = parse_label(ask(VALUE_PROMPT.format(x=key), max_tokens=300, tag=i))
        total += VALUE_SCORE[label]
        with _lock:
            if (key, i) not in _value_seen:
                _value_seen.add((key, i))
                VALUE_LOG.append((len(left), label, C.reachable(left)))
    return total


def judge_answer(nums, answer_text: str) -> float:
    exprs = C.extract_expression(answer_text) or answer_text.strip()
    total = 0.0
    for i in range(VALUE_N):
        out = ask(JUDGE_PROMPT.format(x=hand_str(nums), a=f"{exprs} = 24"), max_tokens=200, tag=i)
        total += VALUE_SCORE["sure" if parse_label(out) == "sure" else "impossible"]
    return total


class Node:
    def __init__(self, left: tuple, trace: list[str]):
        self.left, self.trace = left, trace


def propose(node: Node) -> list[tuple[str, tuple]]:
    text = ask(PROPOSE_PROMPT.format(x=" ".join(C.fmt(v) for v in node.left)), max_tokens=500)
    return parse_steps(text, len(node.left) - 1)[:MAX_CAND]


def run_tot(nums, b: int) -> dict:
    """Breadth-first Tree of Thoughts. Returns the answer plus diagnostics."""
    start = tuple(sorted(Fraction(n) for n in nums))
    frontier = [Node(start, [])]
    info = {"answer": None, "reached24": False, "viable_after": []}
    for step in range(2):                                   # 4 -> 3 -> 2 numbers
        props = pmap(propose, frontier)
        cands: dict = {}
        for nd, plist in zip(frontier, props):
            for line, left in plist:
                cands.setdefault(left, Node(left, nd.trace + [line]))   # merge same remaining numbers
        if not cands:
            return info
        items = list(cands.values())
        scores = pmap(lambda nd: value_state(nd.left), items)
        order = sorted(range(len(items)), key=lambda i: -scores[i])     # stable: ties keep proposal order
        frontier = [items[i] for i in order[:b]]
        # diagnostic: does the beam still hold a state that can truly reach 24?
        prevs = {}
        for nd in frontier:
            prevs[nd.left] = step_status_chain(start, nd.trace)
        info["viable_after"].append(any(prevs[nd.left] == "viable" for nd in frontier))
    props = pmap(propose, frontier)                         # 2 -> 1 number
    finals: dict = {}
    for nd, plist in zip(frontier, props):
        for line, left in plist:
            if len(left) == 1 and left[0] == C.TARGET:
                finals.setdefault(tuple(nd.trace + [line]), nd.trace + [line])
    if not finals:
        return info
    info["reached24"] = True
    traces = list(finals.values())[:b]
    prompts = [COT_PREFIX + f"Input: {hand_str(nums)}\nSteps:\n" + "\n".join(tr) + "\nAnswer:" for tr in traces]
    answers = pmap(lambda p: ask(p, max_tokens=300), prompts)
    scores = pmap(lambda a: judge_answer(nums, a), answers)
    best = max(range(len(answers)), key=lambda i: (scores[i], -i))
    info["answer"] = answers[best]
    info["any_final_correct"] = any(C.check_answer(a, nums)[0] for a in answers)
    return info


def step_status_chain(start: tuple, trace: list[str]) -> str:
    """'viable' only if every step in the trace is a legal move and the last state can still reach 24."""
    prev = start
    status = "viable"
    for line in trace:
        status = step_status(prev, line)
        if status in ("unparsable", "invalid"):
            return status
        m = FIRST_RE.match(line.strip())
        prev = parse_left(m.group(5))
    return status


# ─────────────────────────────────────────────────────────────────────────────
# Reporting helpers
# ─────────────────────────────────────────────────────────────────────────────
def banner(n: int, title: str) -> None:
    print(f"\n{H}{'═' * 62}\n  EXPERIMENT {n} — {title}\n{'═' * 62}{X}")


def se(k: int, n: int) -> float:
    p = k / n
    return math.sqrt(p * (1 - p) / n) if n else 0.0


def mark(ok: bool, width: int = 1) -> str:
    """Coloured tick/cross, right-aligned to `width` visible characters."""
    return " " * (width - 1) + (f"{G}✓{X}" if ok else f"{R}✗{X}")


class Tracker:
    """Context manager: count the unique prompts a method sends (its request cost)."""

    def __init__(self):
        self.keys: set = set()

    def __enter__(self):
        global _method_keys
        _method_keys = self.keys
        return self

    def __exit__(self, *a):
        global _method_keys
        _method_keys = None

    @property
    def n(self) -> int:
        return len(self.keys)


def experiment_1() -> dict:
    banner(1, "GAME OF 24 ON THE HARDEST HANDS: IO vs CoT vs CoT-SC vs ToT")
    hands = C.pick_problems(N_PROBLEMS, SEED, SET)
    sols = {tuple(r["nums"]): r["example"] for r in C.ranked()}
    print(f"\n  Model: {MODEL}   hands: {len(hands)}   CoT-SC k={SC_K}   ToT b=1 and b={BIG_B}   "
          f"value samples/state: {VALUE_N}")
    kind = ("hands with exactly one solution" if SET == "unique"
            else "hands whose only solutions need a fractional step")
    print(f"  Test set: {kind} (seeded sample); answers are checked by exact arithmetic.\n")
    print(f"  {'Hand':<14} {'IO':>3} {'CoT':>4} {'SC':>3} {'best-k':>7} {'ToT1':>5} {'ToT' + str(BIG_B):>5}"
          f"   requests: IO / CoT-SC / ToT b=1 + b={BIG_B}")
    print(f"  {'─' * 14} {'─' * 3} {'─' * 4} {'─' * 3} {'─' * 7} {'─' * 5} {'─' * 5}   {'─' * 38}")
    res = defaultdict(list)
    cot_first, tot_info = [], {1: [], BIG_B: []}
    cost = defaultdict(list)
    for nums in hands:
        row = {}
        with Tracker() as t:
            row["io"], _ = run_io(nums)
        cost["io"].append(t.n)
        with Tracker() as t:
            outs = cot_samples(nums, max(SC_K, 1))
        samples_ok = [C.check_answer(o, nums)[0] for o in outs]
        row["cot"] = samples_ok[0]
        row["sc"] = majority(outs, nums)
        row["bestk"] = any(samples_ok)
        cost["cot"].append(1)
        cost["sc"].append(t.n)
        cot_first += [first_step_class(o, nums) for o in outs]
        for b, name in ((1, "tot1"), (BIG_B, "totb")):
            with Tracker() as t:
                info = run_tot(nums, b)
            ok = bool(info["answer"]) and C.check_answer(info["answer"], nums)[0]
            row[name] = ok
            cost[name].append(t.n)
            tot_info[b].append(info)
        for k_, v in row.items():
            res[k_].append(v)
        print(f"  {hand_str(nums):<14} {mark(row['io'], 3)} {mark(row['cot'], 4)} {mark(row['sc'], 3)} "
              f"{mark(row['bestk'], 7)} {mark(row['tot1'], 5)} {mark(row['totb'], 5)}   "
              f"{cost['io'][-1]} / {cost['sc'][-1]} / {cost['tot1'][-1]} + {cost['totb'][-1]}")
    return {"hands": hands, "res": res, "cost": cost, "cot_first": cot_first, "tot_info": tot_info, "sols": sols}


PAPER = {"io": 7.3, "cot": 4.0, "sc": 9.0, "bestk": 49.0, "tot1": 45.0, "totb": 74.0}


def report(d: dict) -> None:
    n = len(d["hands"])
    res, cost = d["res"], d["cost"]
    names = [("io", "IO prompt"), ("cot", "CoT prompt"), ("sc", f"CoT-SC (k={SC_K})"),
             ("bestk", f"CoT best of {SC_K}"), ("tot1", "ToT (b=1)"), ("totb", f"ToT (b={BIG_B})")]
    print(f"\n  {L}Success rate on {n} hard hands (exact-arithmetic check){X}\n")
    print(f"  {'Method':<18}{'Solved':>8}{'Success':>9}{'±SE':>7}{'Requests/hand':>15}{'Paper (GPT-4)':>15}")
    print(f"  {'─' * 18}{'─' * 8}{'─' * 9}{'─' * 7}{'─' * 15}{'─' * 15}")
    rate = {}
    for key, label in names:
        k = sum(res[key])
        rate[key] = k / n
        c = cost.get(key) or cost.get("sc")
        avg = sum(c) / len(c)
        print(f"  {label:<18}{f'{k}/{n}':>8}{k / n:>9.0%}{se(k, n):>7.0%}{avg:>15.1f}{PAPER[key]:>14.1f}%")
    print(f"\n  {D}Requests = unique prompts a method sends for one hand (shared prompts are cached, so the "
          f"real API\n  count is lower). Paper numbers are for GPT-4 on 4nums.com games 901-1,000: a different "
          f"model and\n  test set, so compare the ORDER of the methods, not the percentages.{X}")

    # first-step analysis (Fig. 3b analogue)
    cf = Counter(d["cot_first"])
    tot = sum(cf.values())
    print(f"\n  {L}Where do CoT samples go wrong? (first step of {tot} sampled solutions){X}\n")
    labels = [("viable", "legal step, 24 still reachable"), ("dead", "legal step, but a DEAD END"),
              ("invalid", "illegal step (bad arithmetic/bookkeeping)"), ("unparsable", "could not parse a step")]
    for key, text in labels:
        print(f"  {text:<44}{cf.get(key, 0):>4}  {cf.get(key, 0) / tot:>5.0%}")
    print(f"  {D}Paper (Fig. 3b): ~60% of CoT samples had failed after the first step.{X}")

    # beam diagnostics
    print(f"\n  {L}Does the beam keep a path that can still win? (ToT, checked against the exact solver){X}\n")
    print(f"  {'':<14}{'after step 1':>14}{'after step 2':>14}{'reached 24':>13}{'answer correct':>16}")
    for b in sorted(d["tot_info"]):
        infos = d["tot_info"][b]
        s1 = sum(1 for i in infos if len(i["viable_after"]) > 0 and i["viable_after"][0])
        s2 = sum(1 for i in infos if len(i["viable_after"]) > 1 and i["viable_after"][1])
        r24 = sum(1 for i in infos if i["reached24"])
        corr = sum(res["tot1" if b == 1 else "totb"])
        print(f"  {'ToT b=' + str(b):<14}{f'{s1}/{n}':>14}{f'{s2}/{n}':>14}{f'{r24}/{n}':>13}{f'{corr}/{n}':>16}")

    # value calibration
    print(f"\n  {L}Can the model tell a live state from a dead one? (its sure/likely/impossible rating vs the "
          f"solver){X}\n")
    print(f"  {'Rating':<12}{'states':>8}{'truly reachable':>18}")
    by = defaultdict(lambda: [0, 0])
    for _, label, truth in VALUE_LOG:
        label = "likely" if label == "maybe" else label
        by[label][0] += 1
        by[label][1] += int(truth)
    for label in ("sure", "likely", "impossible"):
        c, t = by[label]
        print(f"  {label:<12}{c:>8}{(f'{t}/{c} = {t / c:.0%}' if c else '-'):>18}")
    allv = len(VALUE_LOG)
    base = sum(1 for _, _, t in VALUE_LOG if t)
    print(f"  {D}Base rate: {base}/{allv} rated states are truly reachable ({base / allv:.0%}). A useful "
          f"rater beats that for 'sure'\n  and falls well below it for 'impossible'.{X}" if allv else "")

    # verdict
    base_best = max(rate["io"], rate["cot"], rate["sc"])
    t5, t1 = rate["totb"], rate["tot1"]
    print(f"\n  {L}Verdict{X}")
    if max(rate["io"], rate["cot"]) >= CEILING:
        print(f"  Ceiling: a plain prompt already solves ≥{CEILING:.0%} of these hands, so there is little "
              f"room for ToT to help.\n  That is itself a result: today's models can brute-force Game of 24 "
              f"without search. Try a smaller model\n  with GEMINI_MODEL / GROQ_MODEL to bring the gap back.")
    elif t5 > base_best:
        gain = round((t5 - base_best) * n)
        print(f"  ToT (b={BIG_B}) solved {gain} more hand(s) than the best non-search method "
              f"({t5:.0%} vs {base_best:.0%}).")
        if t5 > t1:
            print(f"  Breadth helped: b={BIG_B} beat greedy b=1 ({t5:.0%} vs {t1:.0%}), as in the paper (74% vs 45%).")
        elif t5 == t1:
            print(f"  Breadth did not help here: b=1 and b={BIG_B} tie at {t1:.0%} (paper: 45% vs 74%).")
        else:
            print(f"  Breadth did not help here: b=1 ({t1:.0%}) beat b={BIG_B} ({t5:.0%}); the paper saw the opposite.")
    elif t5 == base_best:
        print(f"  No gain: ToT (b={BIG_B}) ties the best non-search method at {t5:.0%}.")
    else:
        print(f"  ToT did not help here: {t5:.0%} vs {base_best:.0%} for the best non-search method. "
              f"The beam diagnostics and the\n  value-rating table above show where the search broke down.")
    print(f"  {D}Small sample: one hand = {1 / n:.0%}. Treat differences of 1-2 hands as noise.{X}")


def main() -> None:
    try:
        small = 4 + (2 * MAX_CAND + 1) * VALUE_N                                   # ToT b=1, worst case
        big = 1 + 3 * BIG_B + (MAX_CAND + BIG_B * MAX_CAND + BIG_B) * VALUE_N      # ToT b=BIG_B, worst case
        per = 1 + SC_K + small + big
        print(f"{D}Plan: {N_PROBLEMS} hands, up to ~{N_PROBLEMS * per} model requests in the worst case; usually "
              f"somewhat\nfewer (identical prompts are cached and shared). Parallel workers: {WORKERS}. "
              f"TOT_QUICK=1 shrinks the run.{X}")
        resolve_model()
        d = experiment_1()
        report(d)
    except DailyLimit as exc:
        print(f"\n{R}Stopped by a rate limit:{X} {exc}")
        print(f"{D}Every finished call is cached in {CACHE_PATH.name}. Run `python main.py` again later "
              f"(or after the limit\nresets) and it resumes where it stopped without repeating work.{X}")
        raise SystemExit(2)
    print(f"\n  {D}API calls this run: {_calls}   served from cache: {_hits}{X}")
    print(f"\n{H}{'═' * 62}\n  tot_experiments.py complete\n{'═' * 62}{X}\n")


if __name__ == "__main__":
    main()