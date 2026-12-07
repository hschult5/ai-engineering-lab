import pytest

from ai_engineering_lab.chunking import chunk_words


@pytest.mark.parametrize(
    "test_input,expected",
    [
        (("a b c d e f g", 3, 1), ["a b c", "c d e", "e f g"]),
        (("a b c d e f g h", 3, 1), ["a b c", "c d e", "e f g", "g h"]),
        (("a b c", 3, 1), ["a b c"]),
        (("a b", 5, 0), ["a b"]),
    ],
)
def test_chunk_words_correct(test_input, expected):
    assert chunk_words(*test_input) == expected


def test_chunk_words_empty():
    assert chunk_words("", 2, 1) == []


@pytest.mark.parametrize(
    "test_input_error,expected_error",
    [
        (("a b c d e f g", 0, 1), ValueError),
        (("a b c d e f g h", 3, -1), ValueError),
        (("a b c", 3, 3), ValueError),
    ],
)
def test_chunk_words_error(test_input_error, expected_error):
    with pytest.raises(expected_error):
        chunk_words(*test_input_error)
