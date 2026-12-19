def decode_bio(tags: list[str]) -> list[tuple[str, int, int]]:
    """Entity spans (type, start, end_exclusive) from BIO tags, lenient about stray I- tags."""
    # TODO
    spans = []
    i = 0
    n = len(tags)
    while i < n:
        if tags[i] == 'O':
            i += 1
            continue 
        prefix, etype = tags[i].split('-', 1)
        j = i + 1
        while j < n:
            if tags[j] == 'O':
                break 
            prefix_j, etype_j = tags[j].split('-', 1)
            if etype == etype_j and prefix_j != 'B':
                j += 1
            else:
                break 
        spans.append((etype, i, j))
        i = j
    return spans
