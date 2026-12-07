import math
from math import isclose

import pytest

from ai_engineering_lab.cost import estimate_cost

test_data_correct = [
    (1200, 300, 2.5, 10.0, 0.006),
    (0, 300, 2.5, 10.0, 0.003),
    (1200, 0, 2.5, 10.0, 0.003),
    (0, 0, 2.5, 10.0, 0.3),
]
test_data_not_correct = [
    (-1, 300, 2.5, 10.0, ValueError),
    (1200, -1, 2.5, 10.0, ValueError),
    (1200, 300, -0.1, 10.0, ValueError),
    (1200, 300, 2.5, -10.0, ValueError),
    (1200, 300, math.inf, 10.0, ValueError),
    (1200, 300, 2.5, math.inf, ValueError),
]


@pytest.mark.parametrize(
    "input_tokens, output_tokens, price_in, price_out, expected", test_data_correct
)
def test_estimate_cost_correct(
    input_tokens, output_tokens, price_in, price_out, expected
):
    cost = estimate_cost(input_tokens, output_tokens, price_in, price_out)
    assert isclose(cost, expected)


@pytest.mark.parametrize(
    "input_tokens, output_tokens, price_in, price_out, expected", test_data_not_correct
)
def test_estimate_cost_not_correct(
    input_tokens, output_tokens, price_in, price_out, expected
):
    with pytest.raises(expected):
        estimate_cost(input_tokens, output_tokens, price_in, price_out)
