def jaccard_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    """
    Jaccard similarity between two documents' token SETS (duplicate
    tokens within a document collapse together; only distinct tokens
    matter): `|intersection| / |union|`, `1.0` for two documents with
    an identical set of distinct tokens, `0.0` for two documents that
    share no tokens at all.
    """
    tokens_a_set = set(tokens_a)
    tokens_b_set = set(tokens_b)
    hop = tokens_a_set | tokens_b_set
    giao = tokens_a_set & tokens_b_set
    return len(giao) / len(hop)

def deduplicate_documents(documents: list[list[str]], threshold: float) -> list[int]:
    """
    Greedily keeps a document unless it is a NEAR-DUPLICATE (Jaccard
    similarity `>= threshold`) of a document ALREADY KEPT. Processes
    documents in order, and returns the INDICES of the kept documents
    (into the original `documents` list), in the order they were kept.
    """
    n = len(documents)
    ans = [0]
    for i in range(1, n):
        ok = True
        for j in ans:
            if jaccard_similarity(documents[i], documents[j]) >= threshold:
                ok = False
                break 
        if ok:
            ans.append(i)
    return ans
