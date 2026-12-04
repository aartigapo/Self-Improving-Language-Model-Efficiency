"""Calculus answer checker: returns 1 if the model's final answer equals the reference."""
import re
import signal
from contextlib import contextmanager

import sympy as sp
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)

TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

x = sp.Symbol("x")
TIME_LIMIT_SECONDS = 2
TEST_POINTS = [0.37, 1.91, 2.53]


@contextmanager
def time_limit(seconds):
    if not hasattr(signal, "SIGALRM"):  # Windows has no alarm signal: run without a limit
        yield
        return

    def handler(signum, frame):
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)

def extract_final_answer(model_text: str) -> str | None:
    """Return the text after the LAST 'Answer:' in the model's output, or None
    if there isn't one."""
    matches = list(re.finditer(r"answer\s*:", model_text, flags=re.IGNORECASE))
    if not matches:
        return None
    rest = model_text[matches[-1].end():].split("\n")[0]
    rest = rest.strip().rstrip(".").strip().strip("$").strip()
    if "=" in rest:
        rest = rest.rsplit("=", 1)[1].strip()
    return rest or None

def parse_answer(text: str, is_latex: bool | None = None):
    """Turn an answer (LaTeX or plain text) into a SymPy expression, or None if
    it can't be read."""
    try:
        if is_latex is None:
            is_latex = ("\\" in text) or ("{" in text) or ("}" in text)
        if is_latex:
            result = parse_latex(text)
        else:
            text = text.replace("∞", "oo").replace("−", "-")
            result = parse_expr(text, local_dict={"x": x}, transformations=TRANSFORMS)
        return result if isinstance(result, sp.Basic) else None
    except Exception:
        return None

def _has_infinity(expr) -> bool:
    return expr.has(sp.oo, -sp.oo, sp.zoo, sp.nan)

def _numbers_match(a, b) -> bool:
    """Compare two expressions at a few odd points. Needs >= 2 valid points, all matching."""
    valid = 0
    for pt in TEST_POINTS:
        try:
            va = complex(a.subs(x, pt).evalf())
            vb = complex(b.subs(x, pt).evalf())
        except Exception:
            continue
        values = (va.real, va.imag, vb.real, vb.imag)
        if any(v != v or abs(v) == float("inf") for v in values):
            continue
        if abs(va.imag) > 1e-9 or abs(vb.imag) > 1e-9:
            continue
        if abs(va.real - vb.real) > 1e-6:
            return False
        valid += 1
    return valid >= 2


def _equal(a, b) -> bool:
    # Identical expressions are equal (covers things like oo*I)
    if a == b:
        return True
    # Anything infinite must match exactly, so never fall through to simplify
    if _has_infinity(a) or _has_infinity(b):
        return False
    if sp.simplify(a - b) == 0:
        return True
    return _numbers_match(a, b)

def check(model_text: str, reference: str, allow_constant: bool = False) -> int:
    """1 if the model's final answer is mathematically equal to the reference,
    else 0.

    allow_constant=True is used for Integrals: answers that differ only by a
    constant (+C) count as correct.
    """
    try:
        with time_limit(TIME_LIMIT_SECONDS):
            answer_text = extract_final_answer(model_text)
            if answer_text is None:
                return 0
            model = parse_answer(answer_text)
            ref = parse_answer(reference, is_latex=True)
            if model is None or ref is None:
                return 0

            if allow_constant:
                model = model.subs({s: 0 for s in model.free_symbols if s.name == "C"})
                diff = sp.diff(model - ref, x)
                return int(_equal(diff, sp.Integer(0)))

            return int(_equal(model, ref))
    except Exception:
        return 0