from pprint import pprint

import tiktoken
from tiktoken import Encoding
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from ai_engineering_lab.tokenizer import (
    get_other_language_token_premium,
    get_token_count,
)


def init_huggingface_tokenizer(
    tokenizer_name: str,
) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(tokenizer_name)


def init_tiktoken_tokenizer(tokenizer_name: str) -> Encoding:
    return tiktoken.encoding_for_model(tokenizer_name)


def get_huggingface_input_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    sentence: str,
) -> list[int]:
    return tokenizer.encode(sentence, add_special_tokens=False)


def get_huggingface_input_token_text(
    tokenizer: PreTrainedTokenizerBase,
    token_ids: list[int],
) -> list[str]:
    return tokenizer.convert_ids_to_tokens(token_ids)


def get_tiktoken_input_token_ids(
    tokenizer: Encoding,
    sentence: str,
) -> list[int]:
    return tokenizer.encode(sentence)


def get_tiktoken_input_token_text(
    tokenizer: Encoding,
    token_ids: list[int],
) -> list[str]:
    return [
        tokenizer.decode_single_token_bytes(token).decode(
            "utf-8", errors="backslashreplace"
        )
        for token in token_ids
    ]


def build_tokenizer_result(
    english_ids: list[int],
    german_ids: list[int],
    english_texts: list[str],
    german_texts: list[str],
) -> dict:
    english_count = get_token_count(english_ids)
    german_count = get_token_count(german_ids)

    return {
        "tokens_as_text_ger": german_texts,
        "tokens_as_text_eng": english_texts,
        "token_ids_ger": german_ids,
        "token_ids_eng": english_ids,
        "number_tokens_ger": german_count,
        "number_tokens_eng": english_count,
        "german_premium": get_other_language_token_premium(english_count, german_count),
    }


def main() -> None:
    huggingface_tokenizer_name = "google-bert/bert-base-multilingual-cased"
    tiktoken_tokenizer_name = "gpt-4o"

    eng_sentence = (
        "Residential building insurance only covers flood damage "
        "if additional natural hazard insurance is included."
    )

    ger_sentence = (
        "Die Wohngebäudeversicherung übernimmt Überschwemmungsschäden "
        "nur bei einer zusätzlichen Elementarschadenversicherung."
    )

    huggingface_tokenizer = init_huggingface_tokenizer(huggingface_tokenizer_name)
    tiktoken_tokenizer = init_tiktoken_tokenizer(tiktoken_tokenizer_name)

    # Hugging Face
    hf_eng_ids = get_huggingface_input_token_ids(huggingface_tokenizer, eng_sentence)
    hf_ger_ids = get_huggingface_input_token_ids(huggingface_tokenizer, ger_sentence)

    hf_result = build_tokenizer_result(
        english_ids=hf_eng_ids,
        german_ids=hf_ger_ids,
        english_texts=get_huggingface_input_token_text(
            huggingface_tokenizer, hf_eng_ids
        ),
        german_texts=get_huggingface_input_token_text(
            huggingface_tokenizer, hf_ger_ids
        ),
    )

    # tiktoken
    tk_eng_ids = get_tiktoken_input_token_ids(tiktoken_tokenizer, eng_sentence)
    tk_ger_ids = get_tiktoken_input_token_ids(tiktoken_tokenizer, ger_sentence)

    tk_result = build_tokenizer_result(
        english_ids=tk_eng_ids,
        german_ids=tk_ger_ids,
        english_texts=get_tiktoken_input_token_text(tiktoken_tokenizer, tk_eng_ids),
        german_texts=get_tiktoken_input_token_text(tiktoken_tokenizer, tk_ger_ids),
    )

    print("Hugging Face:")
    pprint(hf_result)

    print("\ntiktoken:")
    pprint(tk_result)


if __name__ == "__main__":
    main()
