from math import isfinite


def estimate_cost(
    input_tokens: int, output_tokens: int, price_in: float, price_out: float
) -> float:
    """Calculate the total cost of an AI model request.

    Args:
        input_tokens (int): Number of input tokens.
        output_tokens (int): Number of output tokens.
        price_in (float): Price per one million input tokens.
        price_out (float): Price per one million output tokens.

    Returns:
        float: Total cost of the request in the currency of the
            provided prices.

    Raises:
        ValueError: If any of the provided values is negative or not finite.
    """
    if (
        input_tokens < 0.0
        or not isfinite(input_tokens)
        or output_tokens < 0.0
        or not isfinite(output_tokens)
        or price_in < 0.0
        or not isfinite(price_in)
        or price_out < 0.0
        or not isfinite(price_out)
    ):
        raise ValueError("All inputs must not be negative and finite.")

    in_cost = (input_tokens / 1e6) * price_in
    out_cost = (output_tokens / 1e6) * price_out

    total_cost = in_cost + out_cost
    return total_cost
