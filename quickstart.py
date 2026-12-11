import os

import anthropic
from dotenv import load_dotenv

from ai_engineering_lab.cost import estimate_cost, retrieve_cost


def load_config() -> None:
    load_dotenv()

    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("Missing required environment variable: ANTHROPIC_API_KEY")


load_config()

client = anthropic.Anthropic()

input_model_name = "claude-haiku-5-5"

message = client.messages.create(
    model=input_model_name,
    max_tokens=1000,
    messages=[
        {
            "role": "user",
            "content": "What should I search for to find the latest developments in renewable energy?",
        }
    ],
)

for block in message.content:
    if block.type == "text":
        print(block.text)

price_tokens_in, price_tokens_out = retrieve_cost(
    message.model, message.usage.input_tokens
)


print("Input tokens: " + str(message.usage.input_tokens))
print("Output tokens: " + str(message.usage.output_tokens))
print(
    "Est. price: "
    + str(
        estimate_cost(
            message.usage.input_tokens,
            message.usage.output_tokens,
            price_tokens_in,
            price_tokens_out,
        )
    )
)
