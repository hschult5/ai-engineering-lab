from ai_engineering_lab.chunking import chunk_words

if __name__ == "__main__":
    text = "a b c d e f g h i j k l m n o p q r s t u v w x y z"
    size = 4
    overlap = 3

    out = chunk_words(text, size, overlap)
    print(out)
