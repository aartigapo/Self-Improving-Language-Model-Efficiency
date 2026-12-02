import signal

import pytest

from src import sympy_checker
from src.sympy_checker import check

CASES = [
    (r"Answer: -7/(x+4)^2", r"- \frac{7}{(x + 4)^{2}}", False, 1),
    (r"Answer: -7/(x^2+8x+16)", r"- \frac{7}{(x + 4)^{2}}", False, 1),
    (r"Answer: \frac{-7}{(x+4)^{2}}", r"- \frac{7}{(x + 4)^{2}}", False, 1),
    (r"Answer: 10*cos(x).", r"10 \cos{(x )}", False, 1),
    (r"Answer: 10 sin(x)", r"10 \cos{(x )}", False, 0),
    (r"Answer: 9/cos(x)^2", r"\frac{9}{\cos^{2}{(x )}}", False, 1),
    (r"The derivative is 3x^2", r"3 x^{2}", False, 0),
    (r"Answer: ???", r"3 x^{2}", False, 0),
    (r"Answer: 3x^2 + 5", r"3 x^{2}", False, 0),
    (r"Answer: oo", r"\infty", False, 1),
    (r"Answer: 4", r"4", False, 1),
    # Integrals only: delete these three if Integrals were dropped
    (r"Answer: x^3/3 + C", r"\frac{x^{3}}{3}", True, 1),
    (r"Answer: x^3/3 + 5", r"\frac{x^{3}}{3}", True, 1),
    (r"Answer: x^3", r"\frac{x^{3}}{3}", True, 0),
]


@pytest.mark.parametrize("model_text, reference, allow_constant, expected", CASES)
def test_check_table(model_text, reference, allow_constant, expected):
    assert check(model_text, reference, allow_constant=allow_constant) == expected


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="no alarm signal on Windows")
def test_timeout_returns_zero(monkeypatch):
    monkeypatch.setattr(sympy_checker, "TIME_LIMIT_SECONDS", 1)
    model = r"Answer: (x+1)^300*(x+2)^300*(x+3)^300"
    reference = r"(x + 5)^{900} + \sin{(x )}^{50}"
    assert check(model, reference) == 0

def test_complex_infinity_reference_matches_itself():
    assert check(r"Answer: \infty i", r"\infty i") == 1