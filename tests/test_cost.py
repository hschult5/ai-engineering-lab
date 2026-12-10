import math
from math import isclose

import pytest

from ai_engineering_lab.cost import estimate_cost, retrieve_cost

test_data_est_cost_correct = [
    (1200, 300, 2.5, 10.0, 0.006),
    (0, 300, 2.5, 10.0, 0.003),
    (1200, 0, 2.5, 10.0, 0.003),
    (0, 0, 2.5, 10.0, 0.0),
]
test_data_est_cost_not_correct = [
    (-1, 300, 2.5, 10.0, ValueError),
    (1200, -1, 2.5, 10.0, ValueError),
    (1200, 300, -0.1, 10.0, ValueError),
    (1200, 300, 2.5, -10.0, ValueError),
    (1200, 300, math.inf, 10.0, ValueError),
    (1200, 300, 2.5, math.inf, ValueError),
]

test_data_retrieve_cost_correct = [
    # Haiku – alle vier Preiskombinationen
    ("claude-haiku-5-5", 50000, 50000, (0.1, 0.5)),
    ("claude-haiku-5-5", 150000, 150000, (0.5, 2.5)),
    ("claude-haiku-5-5", 50000, 150000, (0.1, 2.5)),
    ("claude-haiku-5-5", 150000, 50000, (0.5, 0.5)),
    # Grenzwertanalyse
    ("claude-haiku-5-5", 99999, 99999, (0.1, 0.5)),
    ("claude-haiku-5-5", 100000, 100000, (0.1, 0.5)),
    ("claude-haiku-5-5", 100001, 100001, (0.5, 2.5)),
    ("claude-haiku-5-5", 100000, 100001, (0.1, 2.5)),
    ("claude-haiku-5-5", 100001, 100000, (0.5, 0.5)),
    # Fable
    ("claude-fable-5-2", 50000, 50000, (8.0, 40.0)),
    ("claude-fable-5-2", 150000, 150000, (8.0, 40.0)),
    # Opus
    ("claude-opus-5-5", 50000, 50000, (4.0, 20.0)),
    ("claude-opus-5-5", 150000, 150000, (4.0, 20.0)),
    # Sonnet
    ("claude-sonnet-5-5", 50000, 50000, (2.0, 10.0)),
    ("claude-sonnet-5-5", 150000, 150000, (2.0, 10.0)),
    # Zero tokens
    ("claude-haiku-5-5", 0, 0, (0.1, 0.5)),
    ("claude-haiku-5-5", 0, 150000, (0.1, 2.5)),
    ("claude-haiku-5-5", 150000, 0, (0.5, 0.5)),
    ("claude-fable-5-2", 0, 0, (8.0, 40.0)),
    ("claude-opus-5-5", 0, 0, (4.0, 20.0)),
    ("claude-sonnet-5-5", 0, 0, (2.0, 10.0)),
    # Whitespace handling
    (" claude-haiku-5-5 ", 100, 100, (0.1, 0.5)),
    ("claude-fable-5-2 ", 100, 100, (8.0, 40.0)),
    (" claude-opus-5-5", 100, 100, (4.0, 20.0)),
    ("\tclaude-sonnet-5-5\n", 100, 100, (2.0, 10.0)),
]

test_data_retrieve_cost_not_correct = [
    # Unknown models
    ("unknown-model", 1000, 1000, "Unknown model name."),
    ("gpt-5", 1000, 1000, "Unknown model name."),
    ("", 1000, 1000, "Unknown model name."),
    ("   ", 1000, 1000, "Unknown model name."),
    ("CLAUDE-HAIKU-5-5", 1000, 1000, "Unknown model name."),
    ("claude-haiku", 1000, 1000, "Unknown model name."),
    # Negative input tokens
    (
        "claude-haiku-5-5",
        -1,
        100,
        "Input tokens and output tokens must be non-negative.",
    ),
    # Negative output tokens
    (
        "claude-haiku-5-5",
        100,
        -1,
        "Input tokens and output tokens must be non-negative.",
    ),
    # Both negative
    (
        "claude-haiku-5-5",
        -1,
        -1,
        "Input tokens and output tokens must be non-negative.",
    ),
    # Negative tokens for other models
    (
        "claude-fable-5-2",
        -1,
        100,
        "Input tokens and output tokens must be non-negative.",
    ),
    (
        "claude-opus-5-5",
        100,
        -1,
        "Input tokens and output tokens must be non-negative.",
    ),
    (
        "claude-sonnet-5-5",
        -1,
        -1,
        "Input tokens and output tokens must be non-negative.",
    ),
    # Validation priority
    ("unknown-model", -1, -1, "Input tokens and output tokens must be non-negative."),
]


@pytest.mark.parametrize(
    "input_tokens, output_tokens, price_in, price_out, expected",
    test_data_est_cost_correct,
)
def test_estimate_cost_correct(
    input_tokens, output_tokens, price_in, price_out, expected
):
    cost = estimate_cost(input_tokens, output_tokens, price_in, price_out)
    assert isclose(cost, expected)


@pytest.mark.parametrize(
    "input_tokens, output_tokens, price_in, price_out, expected",
    test_data_est_cost_not_correct,
)
def test_estimate_cost_not_correct(
    input_tokens, output_tokens, price_in, price_out, expected
):
    with pytest.raises(expected):
        estimate_cost(input_tokens, output_tokens, price_in, price_out)


@pytest.mark.parametrize(
    "model_name, input_tokens, output_tokens, expected_message",
    test_data_retrieve_cost_not_correct,
)
def test_retrieve_cost_not_correct(
    model_name, input_tokens, output_tokens, expected_message
):
    with pytest.raises(ValueError, match=expected_message):
        retrieve_cost(model_name, input_tokens, output_tokens)


@pytest.mark.parametrize(
    "model_name, input_tokens, output_tokens, expected_output",
    test_data_retrieve_cost_correct,
)
def test_retrieve_cost_correct(
    model_name, input_tokens, output_tokens, expected_output
):
    cost = retrieve_cost(model_name, input_tokens, output_tokens)
    assert isclose(cost[0], expected_output[0]) and isclose(cost[1], expected_output[1])
