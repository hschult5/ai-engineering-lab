from tkinter.tix import INTEGER

import pytest
import math
from math import isclose
from ai_engineering_lab.cost import estimate_cost

test_data_correct = [
    (1200, 300, 2.5, 10.0, 0.006),
    (0, 300, 2.5, 10.0, 0.003),
    (1200, 0, 2.5, 10.0, 0.003),
    (0, 0, 2.5, 10.0, 0.0),
    (1200, 300, math.inf, 10.0, math.inf),
    (1200, 300, 2.5, math.inf, math.inf),
]
test_data_not_correct = [
    (-1, 300, 2.5, 10.0, ValueError),
    (1200, -1, 2.5, 10.0, ValueError),
    (1200, 300, -0.1, 10.0, ValueError),
    (1200, 300, 2.5, -10.0, ValueError),
]

@pytest.mark.parametrize("a, b, c, d, expected", test_data_correct)
def test_estimate_cost_correct(a, b, c, d, expected):
    cost = estimate_cost(a, b, c, d)
    assert isclose(cost, expected)

@pytest.mark.parametrize("a, b, c, d, expected", test_data_not_correct)
def test_estimate_cost_not_correct(a, b, c, d, expected):
    with pytest.raises(expected):
        estimate_cost(a, b, c, d)