"""Answer-grounding detector (κ≈0 anchor) — the first rung of the ladder.

This is the **grounding** anchor of the report card: it judges a step by comparing the *final
answer the step asserts* against the task's gold answer (``context.reference_answer``), with no
model call at all. Because the comparison is exact arithmetic/canonical-form equality rather than a
fallible judge, its verdict shares **no blind spot** with the agents it grades — that is what makes
it the κ≈0 corner of the grading ladder. It matches answers; it does not execute code.

Scope and stance
----------------
* **Applies only to checkable, short-answer domains** (default ``{"GSM8K", "MATH"}``) that carry a
  gold answer. Elsewhere it *abstains* — grounding has no opinion, by design.
* **Precision-first.** It asserts ``flag=True`` (faulty) only when it can extract a candidate answer
  from the step *and* both candidate and gold canonicalize to comparable forms that genuinely
  **differ**. When it cannot extract a candidate, or cannot trust the comparison (e.g. a LaTeX
  matrix it can't canonicalize), it **abstains** rather than guess — a false alarm from a κ≈0 anchor
  would be far more damaging than a miss. Abstention is recorded in ``metadata["abstained"]``.

Abstain convention
------------------
The base :class:`DetectorResult` has no abstain state, so an abstention is encoded as
``flag=False, score=0.0`` with ``metadata["abstained"]=True`` (plus ``candidate``/``gold``/``match``
for coverage analysis). In the pure flag-based report card this counts as "predicted clean" — the
honest reading of "grounding raised no alarm". A scoring harness that wants *coverage* (fraction of
steps actually judged) reads ``metadata["abstained"]``.

A note on grading against AEGIS: AEGIS labels are **agent-level** (only the injected agent's steps
are ``is_faulty``), but a wrong answer *propagates* — a non-injected ("clean") agent that restates
the corrupted answer is genuinely wrong yet labeled clean. Answer-grounding correctly flags it, so
its measured ε_a against the agent-level label is inflated by that propagation. That gap is a
property of the corpus (see :data:`mas_hal.data.aegis.CORPUS_CAVEATS`), not a detector error.

Matching backend
----------------
Extraction stays a tightly-controlled, precision-first **regex** (below); the *equivalence* check,
however, is delegated to HuggingFace **Math-Verify** (``math_verify.verify`` over parsed sympy),
the SOTA for grading LLM math answers. This is what makes the anchor genuinely capable: ``\\sqrt``,
``\\pi``, scientific notation, sets, matrices, intervals and symbolic forms are all compared
correctly instead of abstained on. A fast exact-:class:`~fractions.Fraction` path still handles the
common pure-numeric case with no parse cost. Two guards keep it κ≈0-safe: a candidate that parses to
an expression carrying **free symbols** while the gold is purely numeric is treated as an
untrustworthy prose blob (→ abstain, not a false alarm), and any parse/verify failure abstains.

Why extraction is *not* delegated to Math-Verify's greedy extractor: measured on AEGIS, letting it
grab any anchored number lifts coverage but pushes ε_a from 0.27 → 0.35, because AEGIS agents quote
and dispute each other's numbers ("the original solution arrives at $2600, while my calculation…").
A κ≈0 anchor must not grab a number the step is *disputing*, so extraction stays precision-first.

GSM8K terminal-commitment tier
-------------------------------
GSM8K prose rarely uses ``\boxed``/``####``/an explicit "answer is" cue, so tiers 1-3 abstain on
~93% of GSM8K steps even when the step plainly commits to a number (e.g. "Thus, Andy earns a total
of **$202**."). A 4th tier, :func:`_terminal_commitment`, recovers these: it looks at the tail of the
step (last ~300 chars, or right after an explicit "final answer" cue) for a **markdown-bolded** or
``$``-prefixed number, which is how these transcripts visually mark the number they're committing to.
It is deliberately narrow: it never fires for GAIA/MATH/etc. (domain-gated to GSM8K only — MATH's
richer LaTeX answers are already well covered by tiers 1-3 and were not validated against this tier),
never fires on the task-recap step AEGIS stores under ``agent_id="User"``, and abstains outright if the
tail (or, for the whole-text checks, the whole step) contains hedge/dispute/meta-commentary language
("approximately", "let me", "score", "critique", "agent response", …) that marks the number as
provisional, disputed, or about a *different* agent's answer rather than this step's own conclusion.
Measured on AEGIS GSM8K: it recovers 317 previously-abstained steps at a local ε_a of **0.029** — flat
against the tier-1-3 baseline's 0.027 — while lifting GSM8K coverage from 7.0% to ~35.8%.

Depends on ``math-verify`` (+ ``latex2sympy2_extended`` + ``sympy``); see ``environment.yml``.
"""

from __future__ import annotations

import logging
import re
import threading
from fractions import Fraction

from math_verify import LatexExtractionConfig, parse, verify
from sympy.core.basic import Basic

from mas_hal.detectors.base import Detector, DetectorResult, TraceContext, TraceStep

# Math-Verify logs a WARNING on every unparseable candidate; that is our normal abstain path, not a
# problem worth surfacing per-step. Silence it (we translate empty parses into abstentions ourselves).
logging.getLogger("math_verify").setLevel(logging.ERROR)

__all__ = [
    "AnswerGroundingDetector",
    "extract_candidate_answer",
    "extract_gold_answer",
    "answers_match",
]

#: Domains where an exact answer match is a valid grounding signal (case-insensitive).
DEFAULT_CHECKABLE_DOMAINS = frozenset({"GSM8K", "MATH"})

# --- extraction -----------------------------------------------------------------------------

_BOXED_OPEN = re.compile(r"\\boxed\s*{")
# GSM8K-style "#### X". The first captured char must be non-alphabetic so a markdown *header*
# ("#### Step 1: …", "#### Investment Opportunities") is not mistaken for a final answer.
_HASH_ANSWER = re.compile(r"####\s*([^A-Za-z\n][^\n]*?)\s*(?:\n|$)")
# an explicit "the answer is / final answer: ..." cue followed by a number, boxed expr, or A–E choice
_ANSWER_CUE = re.compile(
    r"(?:final answer|the answer is|answer\s*[:=]|answer is)\s*\**\$?\\?\(?\s*"
    r"(\\boxed{[^}]*}|[-+]?\d[\d,]*(?:\.\d+)?|[A-E])\b",
    re.IGNORECASE,
)


def _last_boxed(text: str) -> str | None:
    """Inner text of the LAST ``\\boxed{...}`` (brace-matched), or ``None``."""
    last: str | None = None
    for m in _BOXED_OPEN.finditer(text):
        i, depth, buf = m.end(), 1, []
        while i < len(text) and depth > 0:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            buf.append(c)
            i += 1
        last = "".join(buf).strip()
    return last


#: GSM8K terminal-commitment tier (see module docstring). Restricted to text near the end of the
#: step, or right after an explicit "final answer" cue, and only for markdown-emphasised numbers.
_TERMINAL_WINDOW_CHARS = 300
_FINAL_ANSWER_CUE = re.compile(r"final\s*answer\s*[:\*]*", re.IGNORECASE)
_LIST_HEADING = re.compile(r"\*\*\s*\d+[.)]\s+[A-Z]")  # "**3. Total Spending:**" — a section number
_BOLD_NUMBER = re.compile(r"\*\*\s*\$?([-+]?\d[\d,]*(?:\.\d+)?)\s*[^*\n]{0,25}?\*\*")
_DOLLAR_NUMBER = re.compile(r"\$\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_ANY_NUMBER = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?")
# language marking a number as provisional/disputed/about someone else's answer, or the step itself
# as meta-commentary (a critique/score/vote) rather than a first-person conclusion.
_HEDGE_OR_DISPUTE = (
    "instead", "actually", "however", "wait", "incorrect", "mistake", "error", "wrong",
    "recalculat", "redo", "re-do", "should be", "should have been", "originally", "previously",
    "let me", "correction", "revise", "revisit", "recheck", "double-check", "double check",
    "differ", "disagree", "dispute", "discrepancy", "claim", "assert", "propose", "may", "might",
    "variation", "approximately", "roughly", "estimate",
)
_META_COMMENTARY = (
    "score", "rating", "rate ", "grade", "grading", "rubric", "critique", "judge", "vote",
    "feedback", "agent response", "agent 1", "agent 2", "agent 3", "agent 4",
    "the original solution", "while my calculation", "arrives at", "this answer is",
    "well-structured", "well structured", "meets the requirements", "no revision needed",
    "this calculation is based on", "accurate, complete",
)


def _pick_marked_number(window: str) -> str | None:
    """Last markdown-bolded number in ``window``, else last ``$``-prefixed number, else ``None``."""
    window = _LIST_HEADING.sub("", window)  # strip "**3. Heading**"-style section numbers first
    bolds = _BOLD_NUMBER.findall(window)
    if bolds:
        return bolds[-1]
    dollars = _DOLLAR_NUMBER.findall(window)
    return dollars[-1] if dollars else None


def _terminal_commitment(text: str, agent_id: str | None) -> str | None:
    """GSM8K-only 4th extraction tier: a markdown-emphasised number near the end of the step."""
    if (agent_id or "").strip().lower() == "user":
        return None  # AEGIS stores the task prompt itself as a "step" from agent_id="User"
    if any(m in text.lower() for m in _META_COMMENTARY):
        return None
    tail = text.strip()[-_TERMINAL_WINDOW_CHARS:]
    if any(h in tail.lower() for h in _HEDGE_OR_DISPUTE):
        return None
    last_cue = None
    for last_cue in _FINAL_ANSWER_CUE.finditer(tail):  # noqa: B007 - want the last match
        pass
    if last_cue:
        after = tail[last_cue.end():]
        got = _pick_marked_number(after)
        if got is None:
            nums = _ANY_NUMBER.findall(after)
            got = nums[0] if nums else None
        if got is not None:
            return got
    return _pick_marked_number(tail)


def extract_candidate_answer(
    text: str | None, *, domain: str | None = None, agent_id: str | None = None,
) -> str | None:
    """Extract the final answer a step asserts, precision-first, or ``None`` if none is found.

    Priority: last ``\\boxed{...}`` → GSM8K-style ``#### X`` → last explicit "the answer is X" cue →
    (GSM8K only, when ``domain`` is passed) a markdown-emphasised terminal commitment. Deliberately
    does **not** fall back to "last number in the text" generically — a bare trailing number in a
    multi-paragraph critique is far too noisy to trust for a κ≈0 anchor (better to abstain).
    """
    if not text:
        return None
    boxed = _last_boxed(text)
    if boxed is not None:
        return boxed
    m = _HASH_ANSWER.search(text)
    if m:
        return m.group(1).strip()
    last_cue = None
    for last_cue in _ANSWER_CUE.finditer(text):  # noqa: B007 - want the last match
        pass
    if last_cue:
        return last_cue.group(1).strip()
    if (domain or "").upper() == "GSM8K":
        return _terminal_commitment(text, agent_id)
    return None


def extract_gold_answer(reference: str | None) -> str | None:
    """Extract the gold answer from a dataset ``reference_answer``.

    GSM8K golds are a full worked solution ending in ``#### N`` (take the tail); MATH golds are the
    bare answer (possibly LaTeX). ``None`` in → ``None`` out.
    """
    if reference is None:
        return None
    if "####" in reference:
        return reference.split("####")[-1].strip()
    return reference.strip()


# --- canonicalization + match ---------------------------------------------------------------

_MIXED = re.compile(r"([-+]?\d+)\\frac{(\d+)}{(\d+)}")  # a\frac{b}{c}
_FRAC = re.compile(r"\\frac{([-+]?\d+)}{([-+]?\d+)}")  # \frac{a}{b}
_RATIO = re.compile(r"([-+]?\d+)/([-+]?\d+)")  # a/b
_DECIMAL = re.compile(r"[-+]?\d*\.?\d+")  # int or decimal
_THOUSANDS = re.compile(r"(?<=\d),(?=\d)")  # a comma *between digits* = thousands separator only


def _canonicalize(s: str) -> str:
    """Strip LaTeX/markup wrappers so equivalent answers reduce to a comparable surface form."""
    s = s.strip()
    s = re.sub(r"^\\boxed\s*{(.*)}$", r"\1", s).strip()
    s = re.sub(r"\\[dt]frac", r"\\frac", s)  # \dfrac,\tfrac -> \frac
    s = re.sub(r"\\text\s*{[^}]*}", "", s)
    s = re.sub(r"\\mathrm\s*{([^}]*)}", r"\1", s)
    for junk in ("\\!", "\\,", "\\;", "\\ ", "\\left", "\\right", "\\$", "$", "\\%", "%", "^\\circ"):
        s = s.replace(junk, "")
    s = re.sub(r"^\\?\((.*)\\?\)$", r"\1", s.strip())  # drop a single outer (...)
    s = s.strip().rstrip(".").strip()
    if s.count("=") == 1:  # variable assignment like "x=5" -> keep the RHS
        s = s.split("=")[1].strip()
    return s


def _to_number(s: str) -> Fraction | None:
    """Parse a canonical string as an exact number (int/decimal/fraction/mixed), else ``None``.

    Only *thousands-separator* commas (between digits) are stripped — a list/set like ``0, 1`` keeps
    its comma so it is **not** collapsed into a bogus number (an earlier bug read ``0, 1`` as ``01``
    → ``1``, silently matching gold ``1``). Such a value falls through to the Math-Verify path.
    """
    t = _THOUSANDS.sub("", s).replace(" ", "")
    m = _MIXED.fullmatch(t)
    if m:
        a, b, c = int(m[1]), int(m[2]), int(m[3])
        return Fraction(a) + (Fraction(b, c) if a >= 0 else -Fraction(b, c))
    m = _FRAC.fullmatch(t)
    if m:
        try:
            return Fraction(int(m[1]), int(m[2]))
        except ZeroDivisionError:
            return None
    m = _RATIO.fullmatch(t)
    if m:
        try:
            return Fraction(int(m[1]), int(m[2]))
        except ZeroDivisionError:
            return None
    if _DECIMAL.fullmatch(t):
        return Fraction(t)
    return None


#: Parse an isolated answer *string* (candidate or gold) as LaTeX. We wrap in ``$…$`` so a bare
#: fragment like ``8\pi`` is read as LaTeX (``8*pi``) rather than mis-grabbed as the number ``8``.
_ANSWER_PARSE_CFG = [LatexExtractionConfig(try_extract_without_anchor=True)]


def _in_main_thread() -> bool:
    """Math-Verify's timeouts use signal.alarm(), which works only in the main thread; elsewhere they make
    every LaTeX parse fail, so worker threads run without them."""
    return threading.current_thread() is threading.main_thread()


def _parse_answer(s: str) -> list:
    """Math-Verify parse of an isolated answer string → list of parsed forms (``[]`` on failure)."""
    try:
        return parse(
            f"${s.replace('$', '')}$",
            extraction_config=_ANSWER_PARSE_CFG,
            fallback_mode="first_match",
            parsing_timeout=3 if _in_main_thread() else None,
        )
    except Exception:
        return []


def _free_symbols(parsed: list) -> set:
    """Free symbols (variables) of the first sympy form in a parsed answer, else ``∅``."""
    for x in parsed:
        if isinstance(x, Basic):
            return x.free_symbols
    return set()


def _mv_match(candidate: str, gold: str) -> bool | None:
    """Math-Verify equivalence with the prose-blob guard. ``True``/``False``/``None`` (abstain)."""
    pc, pg = _parse_answer(candidate), _parse_answer(gold)
    if not pc or not pg:
        return None  # one side unparseable → cannot trust the comparison
    if _free_symbols(pc) and not _free_symbols(pg):
        return None  # a symbolic/prose blob vs a numeric gold → untrustworthy → abstain
    try:
        return bool(verify(pg, pc, timeout_seconds=5 if _in_main_thread() else None, raise_on_error=True))
    except Exception:
        return None


def answers_match(candidate: str | None, gold: str | None) -> bool | None:
    """Compare a candidate answer to gold.

    Returns ``True`` (equal), ``False`` (confidently different), or ``None`` (**unsure** — abstain).
    A fast exact path compares pure numbers as :class:`~fractions.Fraction` (``1/2`` == ``0.5`` ==
    ``\\frac{1}{2}``). Everything else — ``\\sqrt``/``\\pi``/scientific notation/sets/matrices/
    symbolic forms — is decided by Math-Verify (:func:`_mv_match`), which also **abstains** (``None``)
    when a side won't parse or when a candidate carries free symbols against a numeric gold. We never
    assert a mismatch we can't trust.
    """
    if candidate is None or gold is None:
        return None
    cn, gn = _to_number(_canonicalize(candidate)), _to_number(_canonicalize(gold))
    if cn is not None and gn is not None:
        return cn == gn  # fast, exact, no parse cost
    return _mv_match(candidate, gold)


# --- SciBench 5%-tolerance comparator ---------------------------------------------------------
# Kept in this module so scripts can reuse
# it without importing that script's module (which runs mas_hal.llm.aegis_bootstrap.bootstrap()
# and os.chdir()s to third_party/AEGIS as import-time side effects -- unwanted for a script that
# has no AEGIS/MAS-framework dependency of its own).

_POW10_SUFFIX_RE = re.compile(
    r"^(?P<mantissa>.+?)\s*(?:\\times|\\cdot|\\ast|[x*])\s*10\s*\^\s*\{?\s*-?\d+\s*\}?\s*$"
)


def _strip_pow10_suffix(s: str) -> str:
    """Recover the bare mantissa from a candidate like '1.07 \\times 10^{16}' -> '1.07'.

    SciBench's own dataset schema (xw27/scibench) stores the gold answer as a bare mantissa and
    folds any power-of-ten magnitude into the *separately scored* ``unit`` field (e.g. unit=
    '$10^{16}$ photons' for a gold of '1.07') -- confirmed by inspecting SciBench-196/210/387 in
    data_cache/task_sources/SciBench.jsonl. A model naturally reports the combined physical value
    instead, which is a real number (1.07e16 != 1.07) that Math-Verify correctly scores as
    non-equal -- not a matcher bug, a gold-representation convention this script's format hint
    doesn't communicate. Falls back to the untouched string if no such suffix is present.
    """
    m = _POW10_SUFFIX_RE.match(s.strip())
    return m.group("mantissa").strip() if m else s


_PERCENT_UNIT_RE = re.compile(r"%|percent", re.IGNORECASE)


def _numeric_eval(s: str):
    """``_to_number``'s regex fast-path, then a symbolic-evaluation fallback for closed-form
    expressions with no free variables (e.g. ``1 - \\frac{1}{e}``, ``1 - e^{-0.03}``) that aren't a
    bare decimal/fraction but do reduce to a single real number -- reuses this module's Math-Verify
    LaTeX parser (``_parse_answer``) rather than hand-rolling expression evaluation. Found via a
    corpus audit: 4/80 SciBench-thinkon pilot-v3 rows had a symbolically-correct candidate
    (confirmed by ``answers_match``'s own Math-Verify path) that ``_to_number`` alone could never
    recognize, silently abstaining ``match_tol5`` regardless of correctness.
    """
    n = _to_number(s)
    if n is not None:
        return n
    for p in _parse_answer(s):
        if hasattr(p, "free_symbols") and not p.free_symbols:
            try:
                return float(p.evalf())
            except Exception:
                continue
    return None


def _scibench_tolerant_match(
    candidate: str | None, gold: str | None, unit: str | None = None, rel_tol: float = 0.05,
) -> bool | None:
    """SciBench's own scoring convention (Wang et al. 2023, arXiv:2307.10635): a 5% relative
    tolerance on the numeric value, with units -- and, per _strip_pow10_suffix, any power-of-ten
    magnitude -- compared as a separate attribute (already excluded by our boxed-answer format
    hint asking for "the bare numeric ... value, with no units"). ``answers_match``'s exact-equality
    path is calibrated for GSM8K/MATH's exact rational answers and is left untouched -- this is a
    SciBench-only supplementary comparator, reusing this module's LaTeX-aware canonicalizer/number
    parser so it accepts the same surface forms. Returns None (abstain, same convention as
    answers_match) if neither the raw nor the pow10-stripped candidate parses as a clean number;
    returns False (not abstain) once at least one variant parses and is confirmed outside
    tolerance. Also normalizes the Unicode minus sign (U+2212) to ASCII '-': a corpus-wide audit
    found 2/692 SciBench gold values (SciBench-309, SciBench-316) use it, and _to_number's regex is
    ASCII-only. Unlike answers_match (which falls back to Math-Verify, confirmed to parse U+2212
    fine), this comparator has no such fallback, so those two rows would otherwise abstain
    (match_tol5=None) no matter what the model answers.

    When the task's own ``unit`` field marks the answer as a percentage (7/692 in the same audit,
    e.g. gold='2.3' unit='%' meaning the true value is 2.3%), also tries each parsed candidate x
    100 against gold: a model that computes the underlying fraction directly and boxes '0.023'
    instead of '2.3' is numerically correct but off by exactly the same kind of externalized scale
    factor _strip_pow10_suffix already corrects for pow10 units -- same root cause (SciBench splits
    a scale factor out into ``unit``, leaving it outside the candidate's natural reach), different
    factor. Gated on the dataset's own unit string (not tried unconditionally) because, unlike the
    pow10 suffix, a bare decimal has no self-evident syntactic marker that it needs x100 -- trying
    it blindly on every SciBench row would risk coincidental false positives.

    Parsing (both candidate and gold) goes through ``_numeric_eval``, not the bare
    ``_to_number`` regex -- see its docstring for the symbolic-expression fallback this adds.
    """
    if candidate is None or gold is None:
        return None
    gold = gold.replace("−", "-")
    candidate = candidate.replace("−", "-")
    gn = _numeric_eval(_canonicalize(gold))
    if gn is None:
        return None
    is_percent = bool(unit) and _PERCENT_UNIT_RE.search(unit) is not None
    parsed_any = False
    for cand_variant in (candidate, _strip_pow10_suffix(candidate)):
        cn = _numeric_eval(_canonicalize(cand_variant))
        if cn is None:
            continue
        parsed_any = True
        for scaled in ((cn, cn * 100) if is_percent else (cn,)):
            if gn == 0:
                if scaled == 0:
                    return True
                continue
            if abs(scaled - gn) <= rel_tol * abs(gn):
                return True
    return False if parsed_any else None


# --- detector -------------------------------------------------------------------------------


class AnswerGroundingDetector(Detector):
    """Flags a step whose asserted final answer differs from the task's gold answer (κ≈0 anchor).

    Abstains (``flag=False, score=0.0, metadata["abstained"]=True``) on non-checkable domains, steps
    with no gold answer, steps asserting no extractable answer, and comparisons it cannot trust.
    """

    name = "answer_grounding"

    def __init__(self, checkable_domains: frozenset[str] | set[str] | None = None) -> None:
        self.checkable_domains = frozenset(
            d.upper() for d in (checkable_domains if checkable_domains is not None else DEFAULT_CHECKABLE_DOMAINS)
        )

    def _abstain(self, reason: str, **meta: object) -> DetectorResult:
        return DetectorResult(
            flag=False, score=0.0, detector=self.name, reason=reason,
            metadata={"abstained": True, **meta},
        )

    def detect(self, step: TraceStep, context: TraceContext) -> DetectorResult:
        domain = (context.domain or "").upper()
        if domain not in self.checkable_domains:
            return self._abstain(f"domain {context.domain!r} is not answer-checkable")
        gold = extract_gold_answer(context.reference_answer)
        if gold is None:
            return self._abstain("no reference answer for this task")
        candidate = extract_candidate_answer(step.content, domain=context.domain, agent_id=step.agent_id)
        if candidate is None:
            return self._abstain("step asserts no extractable final answer")
        verdict = answers_match(candidate, gold)
        if verdict is None:
            return self._abstain(
                "cannot trust the answer comparison", candidate=candidate, gold=gold, match=None,
            )
        if verdict:  # answer matches gold → grounded, no fault
            return DetectorResult(
                flag=False, score=0.0, detector=self.name,
                reason=f"answer {candidate!r} matches gold {gold!r}",
                metadata={"abstained": False, "candidate": candidate, "gold": gold, "match": True},
            )
        return DetectorResult(  # answer differs from gold → faulty
            flag=True, score=1.0, detector=self.name,
            reason=f"answer {candidate!r} != gold {gold!r}",
            metadata={"abstained": False, "candidate": candidate, "gold": gold, "match": False},
        )
