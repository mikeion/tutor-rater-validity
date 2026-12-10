"""The judge's order averaging (eval/judge.py). The model itself needs a GPU; this arithmetic does not."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "train")]
from judge import order_average  # noqa: E402


def test_order_average_reads_the_swapped_prompt_as_one_minus_p_a():
    # Pair 1: P("A") = 0.9 with the first response shown as A, 0.2 when it is shown as B -> (0.9 + 0.8) / 2.
    # Pair 2: P("A") = 0.6 in both orders, so the judge cannot tell them apart -> (0.6 + 0.4) / 2.
    assert order_average([0.9, 0.2, 0.6, 0.6]) == pytest.approx([0.85, 0.5])


def test_order_average_cancels_a_pure_position_bias():
    # A judge that says "A" with probability 0.8 whatever the content gives 0.5 for every pair.
    assert order_average([0.8, 0.8, 0.8, 0.8]) == pytest.approx([0.5, 0.5])


def test_order_average_is_symmetric():
    # Swapping which response is called "first" turns p into 1 - p.
    p = order_average([0.7, 0.4])[0]
    q = order_average([0.4, 0.7])[0]
    assert abs(p + q - 1) < 1e-12
