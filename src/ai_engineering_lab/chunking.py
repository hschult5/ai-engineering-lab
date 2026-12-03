
def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= size:
        raise ValueError("overlap must be < size")
    words = text.split()
    chunks = []
    for i in range(0, len(words),size-overlap):
        if not chunks:
            temp_chunk = ""
            for j in range(i, i + size):
                if j < len(words):
                    temp_chunk += words[j] + " "
                else:
                    pass
            chunks.append(temp_chunk.rstrip())
        elif not set(words[i:i+size]) < set(chunks[-1]):
            temp_chunk = ""
            for j in range(i, i + size):
                if j < len(words):
                    temp_chunk += words[j] + " "
                else:
                    pass
            chunks.append(temp_chunk.rstrip())
        else:
            pass

    return chunks