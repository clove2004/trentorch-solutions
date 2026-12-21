from collections import Counter
from typing import Any

def n_grams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))

def rouge_n(candidate: list[str], reference: list[str], n: int) -> tuple[Any, Any, Any]:
    """Returns (precision, recall, f1) of n-gram overlap."""
    c = n_grams(candidate, n)
    r = n_grams(reference, n)
    giao = c & r
    precision = sum(giao.values()) / sum(c.values()) if sum(c.values()) != 0 else 0.0
    recall = sum(giao.values()) / sum(r.values()) if sum(r.values()) != 0 else 0.0
    f1 = 2*precision*recall / (precision + recall) if (precision + recall) != 0 else 0.0
    return precision, recall, f1


def rouge_l(candidate: list[str], reference: list[str]) -> tuple[Any, Any, Any]:
    """Returns (precision, recall, f1) based on the longest common subsequence."""
    m, k = len(candidate), len(reference)
    dp = [[0] * (k + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, k + 1):
            if candidate[i - 1] == reference[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][k]
    precision = lcs / m if m != 0 else 0.0
    recall = lcs / k if k != 0 else 0.0
    f1 = 2*precision*recall / (precision + recall) if (precision + recall) != 0 else 0.0
    return precision, recall, f1
