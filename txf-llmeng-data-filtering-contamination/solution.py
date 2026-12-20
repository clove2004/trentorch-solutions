def get_ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    """
    Every contiguous `n`-token window in `tokens`, as a SET of tuples
    (duplicates collapse; only distinct n-grams matter).
    """
    if len(tokens) < n:
        return set()
    ans = set()
    for i in range (len(tokens) - n + 1):
        ans.add(tuple(tokens[i:i + n]))
    return ans


def has_contamination(train_doc_tokens: list[str], eval_ngrams: set[tuple[str, ...]], n: int) -> bool:
    """
    `True` if `train_doc_tokens` shares ANY `n`-gram with `eval_ngrams`
    (a set of n-grams drawn from the evaluation set), the signal that
    this training document may leak evaluation content.
    """
    trains_ngrams = get_ngrams(train_doc_tokens, n)
    giao = trains_ngrams & eval_ngrams
    if len(giao) > 0:
        return True
    return False


def filter_contaminated_documents(
    train_documents: list[list[str]], eval_documents: list[list[str]], n: int
) -> list[int]:
    """
    Builds the full set of `n`-grams appearing ANYWHERE in
    `eval_documents`, then returns the INDICES of `train_documents` that
    share NO `n`-gram with that set (the documents safe to keep).
    """
    eval_ngrams = set()
    for doc in eval_documents:
        eval_ngrams |= get_ngrams(doc, n)
    ans = []
    for i in range (len(train_documents)):
        if has_contamination(train_documents[i], eval_ngrams, n) == False:
            ans.append(i)
    return ans
