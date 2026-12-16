def get_token_count(tokens: list[int]) -> int:
    return len(tokens)


def get_other_language_token_premium(
    english_tokens: int,
    other_language_tokens: int,
) -> float:
    if english_tokens <= 0:
        raise ValueError("English token count must be positive.")

    if other_language_tokens < 0:
        raise ValueError("Token count must not be negative.")

    return other_language_tokens / english_tokens
