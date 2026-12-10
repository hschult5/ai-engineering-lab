import json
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


def retrieve_cost(
    model_name: str, input_tokens: int, output_tokens: int
) -> tuple[float, float]:
    model_name = model_name.strip()
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Input tokens and output tokens must be non-negative.")
    with open("data/model_cost.json") as cost_file:
        cost = json.load(cost_file)
        if model_name == "claude-haiku-5-5":
            if input_tokens <= 100000 and output_tokens <= 100000:
                price = (
                    cost[model_name]["input_cost_below_100000"],
                    cost[model_name]["output_cost_below_100000"],
                )
            elif input_tokens > 100000 and output_tokens > 100000:
                price = (
                    cost[model_name]["input_cost_above_100000"],
                    cost[model_name]["output_cost_above_100000"],
                )
            elif input_tokens <= 100000 < output_tokens:
                price = (
                    cost[model_name]["input_cost_below_100000"],
                    cost[model_name]["output_cost_above_100000"],
                )
            elif input_tokens > 100000 >= output_tokens:
                price = (
                    cost[model_name]["input_cost_above_100000"],
                    cost[model_name]["output_cost_below_100000"],
                )

        elif model_name in ("claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5"):
            price = cost[model_name]["input_cost"], cost[model_name]["output_cost"]

        else:
            raise ValueError("Unknown model name.")

        return price
