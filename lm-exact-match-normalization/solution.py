import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    """Lowercase, remove punctuation, drop articles a/an/the, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, golds: list[str]) -> float:
    """1.0 if the normalised prediction equals any normalised gold answer."""
    pred_normal = normalize_answer(prediction)
    for i in range (len(golds)):
        c = normalize_answer(golds[i])
        if pred_normal == c:
            return 1.0
    return 0.0


def token_f1(prediction: str, gold: str) -> float:
    """Token-overlap F1 between normalised strings (multiset intersection)."""
    p = Counter(normalize_answer(prediction).split())
    g = Counter(normalize_answer(gold).split())

    giao = p & g
    num_same = sum(giao.values())
    if sum(p.values()) == 0 and sum(g.values()) == 0:
        return 1.0
    if num_same == 0:
        return 0.0
    P = num_same / sum(p.values())
    R = num_same / sum(g.values())
    return 2 * P * R / (P + R)
