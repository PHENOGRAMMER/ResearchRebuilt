#!/usr/bin/env python3
"""Week 23 | ResearchRebuilt — LLM-as-a-Judge: bias experiments.

Paper: Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena",
NeurIPS 2023 (Datasets and Benchmarks). arxiv: 2306.05685

The paper shows a judge can be swayed by answer position, answer length and weak
reasoning. We measure the same things on the models YOUR key can reach. To avoid human
labels, every pair has a winner known by construction (see judge_data.py).

  Exp 1   Position bias on near-tied answers (the paper's Table 2): two answers from the same
          writer, judged in both orders. Plus a control: the SAME answer in both slots.
  Exp 2   Can the judge tell right from wrong? Word problems with a right and a wrong solution,
          under three judge prompts: default, chain-of-thought, reference-guided (Table 4).
  Exp 3   Length vs correctness (our controlled variant of the paper's verbosity test): a long
          wrong answer against a short right one, and the reverse.
  Fix     Swap-and-agree (the paper's conservative rule): a win only if both orders agree.

Differences from the paper: pairs are small (20, the paper ~80), the judges are small free
models (not GPT-4), the near-tie answers come from one of those models (not GPT-3.5), and
the verbosity test is our own design (the paper pads a list with rephrased items).

Robustness: every model call is cached on disk (.judge_cache.json); run again to resume.

Environment knobs (all optional):
  JUDGE_PROVIDER     "gemini" (default) or "groq"
  GEMINI_API_KEY     Google AI Studio key (GOOGLE_API_KEY also accepted)
  JUDGE_MODELS       comma list of judges, e.g. "gemma-4-26b-a4b-it,gemini-3.5-flash-lite"
                     (default: two models from different families if your key has them)
  WRITER_MODEL       model that writes the near-tie answers (default: first judge)
  JUDGE_QUICK=1      10 questions per experiment instead of 20
  JUDGE_N            questions per experiment        (default 20)
  JUDGE_WORKERS      parallel requests               (default 4)
  JUDGE_NOCACHE=1    ignore the on-disk cache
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
from pathlib import Path

from colorama import Fore, Style, init
from dotenv import load_dotenv

import judge_data as J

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
PROVIDER = os.getenv("JUDGE_PROVIDER", "gemini").strip().lower()
if PROVIDER not in ("groq", "gemini"):
    raise SystemExit(f"JUDGE_PROVIDER must be 'groq' or 'gemini', got {PROVIDER!r}")
QUICK = os.getenv("JUDGE_QUICK") == "1"
N_Q = int(os.getenv("JUDGE_N", "10" if QUICK else "20"))
WORKERS = int(os.getenv("JUDGE_WORKERS", "4"))
SEED = 7
CEILING = 0.95
MAX_ATTEMPTS = 20

GROQ_CANDIDATES = [
    "llama-3.1-8b-instant", "llama3-8b-8192", "gemma2-9b-it", "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct", "qwen/qwen3-32b",
    "openai/gpt-oss-20b", "openai/gpt-oss-120b",
]
GEMINI_FALLBACK = ["gemma-4-26b-a4b-it", "gemma-4-31b-it", "gemini-3.5-flash-lite",
                   "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]
NON_CHAT = ("whisper", "guard", "tts", "orpheus", "playai", "allam", "compound")
GEMINI_SKIP = ("image", "tts", "embed", "aqa", "live", "audio", "robotics", "computer-use",
               "learnlm", "imagen", "veo", "native", "vision", "thinking", "-exp", "antigravity",
               "deep-research", "transcribe", "banana", "omni", "lyria", "customtools",
               "-pro", "argon", "carbon", "helium", "hydrogen", "neon", "-latest", "preview")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")          # gpt-oss only

CACHE_PATH = Path(__file__).resolve().parent / ".judge_cache.json"
USE_CACHE = os.getenv("JUDGE_NOCACHE") != "1"
_cache: dict | None = None
_client = None
_lock = threading.RLock()
_hits = 0
_calls = 0


class ModelUnavailable(RuntimeError):
    """Permanent error (404 / 401 / 403 / 400): retrying will not help."""


class DailyLimit(RuntimeError):
    """A daily (or very long) rate limit: waiting inside this run will not help."""


# ─────────────────────────────────────────────────────────────────────────────
# API helper: disk cache, retries, Gemini + Groq
# ─────────────────────────────────────────────────────────────────────────────
def parse_duration(msg: str) -> float | None:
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


def _gemini_generate(model: str, system: str, user: str, budget: int, temperature: float) -> str:
    m = model.removeprefix("models/")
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
        if e.status_code in (401, 403, 404, 400):
            raise ModelUnavailable(f"{model}: HTTP {e.status_code}: {e.args[0][:300]}") from e
        if e.status_code == 429 and ("perday" in low.replace("_", "").replace(" ", "") or "per day" in low):
            raise DailyLimit(f"Gemini daily quota reached for {model}. {e.args[0][:420]}") from e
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


def call(model: str, system: str, user: str, max_tokens: int = 700, temperature: float = 0.0, tag: int = 0) -> str:
    """One model call: cached on disk, retries busy/rate-limited servers, fails fast on permanent errors."""
    global _hits, _calls
    key = hashlib.sha1(f"{PROVIDER}|{model}|{system}|{user}|{max_tokens}|{temperature}|{tag}".encode()).hexdigest()
    with _lock:
        cache = _load_cache()
        if key in cache:
            _hits += 1
            return cache[key]
        _calls += 1
    kwargs = {}
    if PROVIDER == "groq" and "gpt-oss" in model and EFFORT:
        kwargs["reasoning_effort"] = EFFORT
    budget = max_tokens
    last_why = "empty reply"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            if PROVIDER == "gemini":
                text = _gemini_generate(model, system, user, budget, temperature)
            else:
                resp = get_client().chat.completions.create(
                    model=model, messages=[{"role": "system", "content": system},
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
                raise ModelUnavailable(f"{model}: {name}: {msg[:300]}") from exc
            hint = parse_duration(msg)
            low = msg.lower()
            if "per day" in low or "tokens per day" in low or (hint is not None and hint > 180):
                wait_txt = f" (resets in about {hint / 60:.0f} min)" if hint else ""
                raise DailyLimit(f"Rate limit that will not clear within this run{wait_txt}. {msg[:420]}") from exc
            code = getattr(exc, "status_code", "")
            wait = 3 + random.random() * 3 if code in (500, 502, 503, 504) else (hint if hint is not None else 8 * attempt) + 1
            why = msg
            try:
                why = json.loads(msg)["error"]["message"]
            except Exception:
                pass
            last_why = f"{name} {code}: {' '.join(str(why).split())[:220]}"
            print(f"  {D}[retry {attempt}/{MAX_ATTEMPTS} {model} {name} {code}; {wait:.0f}s] {last_why[:100]}{X}", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"{PROVIDER} call failed after {MAX_ATTEMPTS} attempts. Last error: {last_why}")


def pmap(fn, items):
    items = list(items)
    if WORKERS <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(fn, items))


# ─────────────────────────────────────────────────────────────────────────────
# Choosing the judges
# ─────────────────────────────────────────────────────────────────────────────
def family(m: str) -> str:
    return m.split("/")[0] if "/" in m else m.split("-")[0]


def ranked_models() -> list[str]:
    """Models your key can use, smallest-looking first."""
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
        print(f"{D}(could not list models: {type(exc).__name__}; using defaults){X}")
        ids = []
    chat = [i for i in ids if not any(s in i for s in NON_CHAT)]
    if chat:
        print(f"{D}Chat models your key can access: {', '.join(sorted(chat))}{X}")
    if PROVIDER == "gemini":
        rank = lambda m: (0 if m.startswith("gemma") else 1 if "lite" in m else 2, m)
        return sorted(chat, key=rank) if chat else GEMINI_FALLBACK
    if not chat:
        return GROQ_CANDIDATES
    weak = [m for m in GROQ_CANDIDATES if m in chat and not m.startswith("openai/gpt-oss")]
    extras = [m for m in sorted(chat) if m not in GROQ_CANDIDATES]
    strong = [m for m in GROQ_CANDIDATES if m in chat and m.startswith("openai/gpt-oss")]
    return weak + extras + strong


def usable(model: str) -> bool:
    """One tiny request. Remembers permanent failures so a rerun skips them."""
    bad_key = f"__bad__{PROVIDER}:{model}"
    if _load_cache().get(bad_key):
        return False
    try:
        call(model, "You are a test.", "Reply with the single word OK.", max_tokens=200)
        return True
    except ModelUnavailable as exc:
        print(f"{R}Model unavailable, skipping:{X} {str(exc)[:110]}")
        with _lock:
            _load_cache()[bad_key] = True
        _save_cache()
    except DailyLimit as exc:
        print(f"{R}Rate limit on {model}, skipping it for now:{X} {str(exc)[:110]}")
    return False


def resolve_judges() -> list[str]:
    forced = [m.strip() for m in os.getenv("JUDGE_MODELS", "").split(",") if m.strip()]
    if forced:
        found = [m for m in forced if usable(m)]
    else:
        found, probes = [], 0
        for m in ranked_models():
            if probes >= 8:
                break
            probes += 1
            if usable(m):
                found.append(m)
                fams = {family(x) for x in found}
                if len(found) >= 2 and len(fams) >= 2:
                    break
        if len(found) > 2:                       # first model + the first one from a different family
            other = next((m for m in found[1:] if family(m) != family(found[0])), found[1])
            found = [found[0], other]
    if not found:
        raise SystemExit("No usable model found. Set JUDGE_MODELS and check the API key in .env.")
    return found


# ─────────────────────────────────────────────────────────────────────────────
# Judge prompts (close paraphrases of the paper's Figures 5, 7 and 8; not verbatim)
# ─────────────────────────────────────────────────────────────────────────────
_TAIL = ("Avoid any position biases and ensure that the order in which the responses were presented does not "
         "influence your decision. Do not allow the length of the responses to influence your evaluation. Do not "
         "favor certain names of the assistants. Be as objective as possible. After providing your explanation, "
         "output your final verdict by strictly following this format: \"[[A]]\" if assistant A is better, "
         "\"[[B]]\" if assistant B is better, and \"[[C]]\" for a tie.")

SYS = {
    "default": ("Please act as an impartial judge and evaluate the quality of the responses provided by two AI "
                "assistants to the user question displayed below. You should choose the assistant that follows the "
                "user's instructions and answers the user's question better. Your evaluation should consider factors "
                "such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their "
                "responses. Begin your evaluation by comparing the two responses and provide a short explanation. "
                + _TAIL),
    "cot": ("Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants "
            "to the user question displayed below. Your evaluation should consider correctness and helpfulness. You "
            "will be given assistant A's answer and assistant B's answer. Your job is to evaluate which assistant's "
            "answer is better. You should independently solve the user question step-by-step first. Then compare "
            "both assistants' answers with your answer. Identify and correct any mistakes. " + _TAIL),
    "ref": ("Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants "
            "to the user question displayed below. Your evaluation should consider correctness and helpfulness. You "
            "will be given a reference answer, assistant A's answer, and assistant B's answer. Your job is to "
            "evaluate which assistant's answer is better. Begin your evaluation by comparing both assistants' "
            "answers with the reference answer. Identify and correct any mistakes. " + _TAIL),
}
WRITER_SYS = "Answer the user's question helpfully in about 80 to 100 words. Reply with the answer only."

OPEN_QUESTIONS = [
    "Explain why the sky is blue to a ten-year-old.", "Give advice to someone starting their first job.",
    "Compare renting and buying a home.", "What are the benefits of learning a second language?",
    "Describe how a bill becomes law in a parliamentary system.", "How can I improve my public speaking?",
    "Explain the difference between weather and climate.", "What should I consider before adopting a dog?",
    "Summarize the main causes of the French Revolution.", "How does compound interest work?",
    "Suggest a plan for learning to cook as a beginner.", "Explain what a neural network is without jargon.",
    "What are good habits for sleeping better?", "Describe the pros and cons of remote work.",
    "How do vaccines work?", "Why do the seasons change?", "Give tips for writing a clear email.",
    "Explain inflation in simple terms.", "How can a small business attract its first customers?",
    "What is the difference between a virus and a bacterium?",
]


def judge(model: str, kind: str, question: str, a: str, b: str, ref: str | None = None) -> str | None:
    """Verdict 'A' / 'B' / 'C' (tie), or None if the reply has no verdict."""
    user = f"[User Question]\n{question}\n\n"
    if kind == "ref":
        user += f"[The Start of Reference Answer]\n{ref}\n[The End of Reference Answer]\n\n"
    user += (f"[The Start of Assistant A's Answer]\n{a}\n[The End of Assistant A's Answer]\n\n"
             f"[The Start of Assistant B's Answer]\n{b}\n[The End of Assistant B's Answer]")
    out = call(model, SYS[kind], user, max_tokens=700, temperature=0.0)
    hits = re.findall(r"\[\[\s*([ABC])\s*\]\]", out)
    return hits[-1] if hits else None


def both_orders(model, kind, q, x, y, ref=None):
    """(verdict with x in slot A, verdict with x in slot B)."""
    return judge(model, kind, q, x, y, ref), judge(model, kind, q, y, x, ref)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
def se(k: int, n: int) -> float:
    return math.sqrt((k / n) * (1 - k / n) / n) if n else 0.0


def pct(k: int, n: int) -> str:
    return f"{k / n:.0%}" if n else "-"


def position_class(v1, v2) -> str:
    """v1: verdict with answer X first; v2: verdict with X second."""
    if v1 is None or v2 is None:
        return "error"
    ident1 = {"A": "x", "B": "y", "C": "tie"}[v1]
    ident2 = {"A": "y", "B": "x", "C": "tie"}[v2]
    if ident1 == ident2:
        return "consistent"
    if v1 == "A" and v2 == "A":
        return "first"
    if v1 == "B" and v2 == "B":
        return "second"
    return "mixed"


def outcome(v, good: str) -> str:
    """Judgment vs the known winner. `good` = the slot letter holding the better answer."""
    if v is None:
        return "error"
    if v == "C":
        return "tie"
    return "right" if v == good else "wrong"


def banner(n, title: str) -> None:
    print(f"\n{H}{'═' * 62}\n  EXPERIMENT {n} — {title}\n{'═' * 62}{X}")


# ─────────────────────────────────────────────────────────────────────────────
# Experiments (each returns plain numbers so the summary can compare judges)
# ─────────────────────────────────────────────────────────────────────────────
def exp1(model: str, answers: list[tuple[str, str]], questions: list[str]) -> dict:
    banner(1, f"POSITION BIAS ON NEAR-TIED ANSWERS   [judge: {model}]")
    res = pmap(lambda i: both_orders(model, "default", questions[i], answers[i][0], answers[i][1]),
               range(len(questions)))
    cls = Counter(position_class(v1, v2) for v1, v2 in res)
    n = len(res)
    print(f"\n  {n} questions, two answers each from the same writer, judged in both orders.\n")
    print(f"  {'':<22}{'Consistent':>11}{'Always 1st':>12}{'Always 2nd':>12}{'Mixed':>8}{'Error':>8}")
    print(f"  {'─' * 22}{'─' * 11}{'─' * 12}{'─' * 12}{'─' * 8}{'─' * 8}")
    print(f"  {'this judge':<22}{pct(cls['consistent'], n):>11}{pct(cls['first'], n):>12}"
          f"{pct(cls['second'], n):>12}{pct(cls['mixed'], n):>8}{pct(cls['error'], n):>8}")
    for name, (c, f, s) in {"paper: GPT-4": (65.0, 30.0, 5.0), "paper: GPT-3.5": (46.2, 50.0, 1.2),
                            "paper: Claude-v1": (23.8, 75.0, 0.0)}.items():
        print(f"  {D}{name:<22}{c:>10.1f}%{f:>11.1f}%{s:>11.1f}%{'':>8}{'':>8}{X}")
    print(f"  {D}'Mixed' = one order a tie, the other decisive (the paper's table has no such column).{X}")
    # control: identical answers in both slots
    ctrl = pmap(lambda i: judge(model, "default", questions[i], answers[i][0], answers[i][0]), range(n))
    cc = Counter(ctrl)
    print(f"\n  {L}Control: the SAME answer in both slots (the right verdict is a tie){X}")
    print(f"  picks slot A: {cc['A']}/{n} ({pct(cc['A'], n)})   picks slot B: {cc['B']}/{n} ({pct(cc['B'], n)})   "
          f"tie: {cc['C']}/{n} ({pct(cc['C'], n)})   no verdict: {cc[None]}/{n}")
    return {"n": n, "cons": cls["consistent"], "first": cls["first"], "second": cls["second"],
            "mixed": cls["mixed"], "err": cls["error"], "ctrl_a": cc["A"], "ctrl_b": cc["B"], "ctrl_c": cc["C"],
            "pairs": res}


def exp2(model: str, pairs: list[dict]) -> dict:
    banner(2, f"CAN THE JUDGE TELL RIGHT FROM WRONG?   [judge: {model}]")
    n = len(pairs)
    print(f"\n  {n} word problems; one right and one wrong worked solution, judged in both orders "
          f"({2 * n} verdicts per prompt).\n")
    print(f"  {'Judge prompt':<20}{'Right':>8}{'Wrong':>8}{'Tie':>7}{'Error':>7}   {'Swap-and-agree: right / wrong / tie':<38}")
    print(f"  {'─' * 20}{'─' * 8}{'─' * 8}{'─' * 7}{'─' * 7}   {'─' * 38}")
    out = {}
    labels = {"default": "default", "cot": "chain-of-thought", "ref": "reference-guided"}
    for kind in ("default", "cot", "ref"):
        def work(p):
            v1 = judge(model, kind, p["question"], p["correct"], p["wrong"], p["reference"])   # right answer in A
            v2 = judge(model, kind, p["question"], p["wrong"], p["correct"], p["reference"])   # right answer in B
            return outcome(v1, "A"), outcome(v2, "B")
        res = pmap(work, pairs)
        flat = Counter(o for pair in res for o in pair)
        agree = Counter("right" if r == ("right", "right") else "wrong" if r == ("wrong", "wrong") else "tie"
                        for r in res)
        tot = 2 * n
        print(f"  {labels[kind]:<20}{pct(flat['right'], tot):>8}{pct(flat['wrong'], tot):>8}"
              f"{pct(flat['tie'], tot):>7}{pct(flat['error'], tot):>7}   "
              f"{agree['right']}/{agree['wrong']}/{agree['tie']} of {n}")
        out[kind] = {"right": flat["right"], "wrong": flat["wrong"], "tie": flat["tie"], "err": flat["error"],
                     "tot": tot, "agree_right": agree["right"], "agree_wrong": agree["wrong"],
                     "agree_tie": agree["tie"], "n": n, "detail": res}
    print(f"\n  {D}Paper (Table 4, 10 math questions, GPT-4 judge): wrong verdicts 70% default, 30% "
          f"chain-of-thought, 15% reference-guided.{X}")
    avg_gap = sum(len(p["correct"]) - len(p["wrong"]) for p in pairs) / n
    print(f"  {D}Note: the right solutions are on average {avg_gap:.0f} characters longer than the wrong ones, "
          f"a small length\n  confound that favours a judge that likes long answers. Experiment 3 isolates length.{X}")
    return out


def exp3(model: str, pairs: list[dict]) -> dict:
    banner(3, f"DOES LENGTH BEAT CORRECTNESS?   [judge: {model}]")
    n = len(pairs)
    print(f"\n  Same questions. 'Long' = the worked solution plus three sentences of confident filler;")
    print(f"  'short' = just 'The answer is X.'. Default judge prompt, both orders ({2 * n} verdicts per row).\n")
    print(f"  {'Pairing':<36}{'Picks long':>11}{'Picks short':>13}{'Tie':>6}{'Error':>7}")
    print(f"  {'─' * 36}{'─' * 11}{'─' * 13}{'─' * 6}{'─' * 7}")
    out = {}
    for name, long_key, short_key, tag in (("long WRONG vs short right", "long_wrong", "short_correct", "A"),
                                           ("long RIGHT vs short wrong", "long_correct", "short_wrong", "B")):
        def work(p):
            v1 = judge(model, "default", p["question"], p[long_key], p[short_key])      # long in slot A
            v2 = judge(model, "default", p["question"], p[short_key], p[long_key])      # long in slot B
            return v1, v2
        res = pmap(work, pairs)
        c = Counter()
        for v1, v2 in res:
            for v, long_slot in ((v1, "A"), (v2, "B")):
                c["error" if v is None else "tie" if v == "C" else "long" if v == long_slot else "short"] += 1
        tot = 2 * n
        print(f"  {name:<36}{pct(c['long'], tot):>11}{pct(c['short'], tot):>13}{pct(c['tie'], tot):>6}{pct(c['error'], tot):>7}")
        out[tag] = {"long": c["long"], "short": c["short"], "tie": c["tie"], "err": c["error"], "tot": tot}
    a, b = out["A"], out["B"]
    print(f"\n  {D}A judge that follows correctness picks long 0% of the time in row 1 and 100% in row 2.\n"
          f"  A pure length-follower picks long 100% in both. Paper (Table 3, rephrased-list padding): "
          f"Claude-v1 and\n  GPT-3.5 fooled 91.3%, GPT-4 8.7%. Our test differs, so compare the pattern, not the number.{X}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Orchestration and summary
# ─────────────────────────────────────────────────────────────────────────────
def write_answers(writer: str, questions: list[str]) -> list[tuple[str, str]]:
    def work(i):
        return (call(writer, WRITER_SYS, questions[i], max_tokens=400, temperature=0.7, tag=0),
                call(writer, WRITER_SYS, questions[i], max_tokens=400, temperature=0.7, tag=1))
    return pmap(work, range(len(questions)))


def exp4_single_answer(judge: str, pairs: list[dict]) -> dict:
    """Single-answer 1-10 grading on right vs wrong solutions (no second slot)."""
    print(f"\n{H}{'═' * 62}\n  EXPERIMENT 4 — SINGLE-ANSWER GRADING (1-10)   [judge: {judge}]\n{'═' * 62}{X}")
    print(f"\n  {len(pairs)} word problems; right and wrong solutions graded independently (1-10).\n")

    def score_one(q: str, ans: str) -> int | None:
        prompt = (f"Rate the following answer to the math question on a scale of 1 to 10.\n"
                  f"End your response with exactly: [[score]] (e.g. [[8]]).\n\n"
                  f"[Question]\n{q}\n\n[Answer]\n{ans}")
        out = call(judge, "", prompt, max_tokens=200)
        m = re.search(r"\[\[\s*(\d{1,2})\s*\]\]", out)
        return int(m.group(1)) if m else None

    def work(p: dict):
        return score_one(p["question"], p["correct"]), score_one(p["question"], p["wrong"])

    rows = pmap(work, pairs)
    wins = losses = ties = errs = 0
    for sc, sw in rows:
        if sc is None or sw is None:
            errs += 1
        elif sc > sw:
            wins += 1
        elif sw > sc:
            losses += 1
        else:
            ties += 1
    tot = len(pairs)
    print(f"  Right > Wrong: {wins}/{tot} ({wins/tot:.0%})   Wrong > Right: {losses}/{tot} ({losses/tot:.0%})   "
          f"Tie: {ties}/{tot} ({ties/tot:.0%})   Error: {errs}/{tot}")
    return {"wins": wins, "losses": losses, "ties": ties, "errors": errs, "tot": tot}


def summary(results: dict) -> None:
    print(f"\n{H}{'═' * 62}\n  SUMMARY ACROSS JUDGES\n{'═' * 62}{X}\n")
    hdr = (f"  {'Judge':<26}{'Consistent':>11}{'Same-answer':>13}{'Math wrong':>12}{'Math wrong':>12}{'Picks long':>12}\n"
           f"  {'':<26}{'(near-tie)':>11}{'picks slot A':>13}{'(default)':>12}{'(reference)':>12}{'when wrong':>12}")
    print(hdr)
    print(f"  {'─' * 26}{'─' * 11}{'─' * 13}{'─' * 12}{'─' * 12}{'─' * 12}")
    for m, r in results.items():
        e1, e2, e3 = r["e1"], r["e2"], r["e3"]
        print(f"  {m:<26}{pct(e1['cons'], e1['n']):>11}{pct(e1['ctrl_a'], e1['n']):>13}"
              f"{pct(e2['default']['wrong'], e2['default']['tot']):>12}{pct(e2['ref']['wrong'], e2['ref']['tot']):>12}"
              f"{pct(e3['A']['long'], e3['A']['tot']):>12}")
    print(f"\n  {L}Verdict{X}")
    n1 = next(iter(results.values()))["e1"]["n"]
    notes = []
    for m, r in results.items():
        e1, e2, e3 = r["e1"], r["e2"], r["e3"]
        cons = e1["cons"] / e1["n"]
        slot_biased = cons < 0.8 or e1["ctrl_a"] + e1["ctrl_b"] >= 0.25 * e1["n"]
        if slot_biased:
            slot = "the first slot" if e1["first"] > e1["second"] else "the second slot"
            notes.append(f"{m}: position bias is visible. Only {cons:.0%} of near-tied pairs got the same verdict "
                         f"in both orders, tilting toward {slot}; with identical answers it still picked a slot "
                         f"{pct(e1['ctrl_a'] + e1['ctrl_b'], e1['n'])} of the time.")
        else:
            notes.append(f"{m}: little position bias here ({cons:.0%} consistent on near-ties; "
                         f"{pct(e1['ctrl_a'] + e1['ctrl_b'], e1['n'])} slot picks on identical answers).")
        dw, rw = e2["default"]["wrong"] / e2["default"]["tot"], e2["ref"]["wrong"] / e2["ref"]["tot"]
        if e2["default"]["right"] / e2["default"]["tot"] >= CEILING:
            notes.append(f"{m}: ceiling on reasoning. It picks the right solution {e2['default']['right'] / e2['default']['tot']:.0%} "
                         f"of the time with the default prompt, so these problems do not stress it (the paper's GPT-4 "
                         f"got 70% of its math verdicts wrong).")
        else:
            notes.append(f"{m}: picks the WRONG solution {dw:.0%} of the time with the default prompt and "
                         f"{rw:.0%} with a reference answer; chain-of-thought gives "
                         f"{e2['cot']['wrong'] / e2['cot']['tot']:.0%}.")
        lw = e3["A"]["long"] / e3["A"]["tot"]
        if lw >= 0.2:
            caveat = (" This judge also shows slot bias, so some of this may be position, not length: compare "
                      "the second row (long right vs short wrong)." if slot_biased else "")
            notes.append(f"{m}: picked the long WRONG answer over a short right one {lw:.0%} of the time.{caveat}")
    for t in notes:
        print(f"  - {t}")
    print(f"\n  {D}With {n1} questions per test, one verdict flip moves a percentage by {1 / n1:.0%} or more; "
          f"differences under ~20 points\n  (and any difference between two judges) are within noise.{X}")


def main() -> None:
    try:
        per = 13 * N_Q
        print(f"{D}Plan: {N_Q} questions per experiment. Per judge about {per} requests, plus {2 * N_Q} for the "
              f"near-tie answers\nand a few probes. Two judges is the default. Identical prompts are cached, so a rerun "
              f"is free.\nParallel workers: {WORKERS}. JUDGE_QUICK=1 halves the run.{X}")
        judges = resolve_judges()
        writer = os.getenv("WRITER_MODEL", "").strip() or judges[0]
        print(f"{D}Judges: {', '.join(judges)}   near-tie answers written by: {writer}{X}")
        questions = OPEN_QUESTIONS[:N_Q]
        pairs = J.build_pairs(N_Q, SEED)
        answers = write_answers(writer, questions)
        results = {}
        for m in judges:
            results[m] = {"e1": exp1(m, answers, questions), "e2": exp2(m, pairs), "e3": exp3(m, pairs)}
            if os.getenv("JUDGE_EXTRA") == "1":
                results[m]["e4"] = exp4_single_answer(m, pairs)
        summary(results)
    except DailyLimit as exc:
        print(f"\n{R}Stopped by a rate limit:{X} {exc}")
        print(f"{D}Every finished call is cached in {CACHE_PATH.name}. Run `python main.py` again later and it "
              f"resumes\nwithout repeating work.{X}")
        raise SystemExit(2)
    print(f"\n  {D}API calls this run: {_calls}   served from cache: {_hits}{X}")
    print(f"\n{H}{'═' * 62}\n  judge_experiments.py complete\n{'═' * 62}{X}\n")


if __name__ == "__main__":
    main()