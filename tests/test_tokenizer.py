import pytest

from ai_engineering_lab.tokenizer import (
    get_other_language_token_premium,
    get_token_count,
)


@pytest.mark.parametrize(
    "tokens, expected",
    [
        ([101, 102, 103], 3),
        ([101], 1),
        ([], 0),
    ],
)
def test_get_token_count(tokens: list[int], expected: int) -> None:
    assert get_token_count(tokens) == expected


@pytest.mark.parametrize(
    "english_tokens, other_language_tokens, expected",
    [
        (10, 15, 1.5),
        (10, 10, 1.0),
        (10, 5, 0.5),
        (10, 0, 0.0),
        (10, 13, 1.3),
    ],
)
def test_get_other_language_token_premium(
    english_tokens: int,
    other_language_tokens: int,
    expected: float,
) -> None:
    assert get_other_language_token_premium(
        english_tokens, other_language_tokens
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "english_tokens, other_language_tokens",
    [
        (0, 10),
        (0, 0),
        (-1, 10),
        (10, -1),
    ],
)
def test_invalid_token_counts(
    english_tokens: int,
    other_language_tokens: int,
) -> None:
    with pytest.raises(ValueError):
        get_other_language_token_premium(english_tokens, other_language_tokens)
