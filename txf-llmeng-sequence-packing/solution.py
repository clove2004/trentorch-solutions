import numpy as np


def pack_sequences(
    examples: list[list[int]], context_length: int, pad_token: int
) -> tuple[list[list[int]], list[list[int]]]:
    """
    Concatenates every example end-to-end into ONE long stream, then
    chops it into fixed-length chunks of `context_length` (the LAST
    chunk padded with `pad_token` if it's short), filling the model's
    fixed context window far more efficiently than padding every SHORT
    example individually up to `context_length` on its own. Also
    returns, for every packed position, WHICH original example (by
    index into `examples`) it came from (`-1` for padding).
    """
    ans = []
    ans_id = []
    id_flat = []
    exam_flat = []
    for i in range (len(examples)):
        for j in examples[i]:
            id_flat.append(i)
            exam_flat.append(j)
    for start in range (0, len(exam_flat), context_length):
        end = min(start + context_length, len(exam_flat))
        lst_exam = exam_flat[start:end]
        lst_id = id_flat[start:end]
        if len(lst_exam) < context_length:
            lst_id += (context_length - len(lst_exam)) * [-1]
            lst_exam += (context_length - len(lst_exam)) * [pad_token]
        ans.append(lst_exam)
        ans_id.append(lst_id)
    return ans, ans_id

def build_intra_document_mask(doc_ids: list[int]) -> np.ndarray:
    """
    An additive attention mask preventing a packed sequence's positions
    from attending ACROSS example boundaries: position `i` may attend to
    position `j` only if `j <= i` (ordinary causality) AND `j` belongs to
    the SAME original example as `i` (never a different, unrelated
    example that merely happens to sit nearby after packing). Padding
    positions (`doc_ids == -1`) may attend to nothing.
    """
    n = len(doc_ids)
    mask = np.full((n, n), -np.inf)
    for i in range (n):
        for j in range (i + 1):
            if doc_ids[i] == doc_ids[j] and doc_ids[i] != -1:
                mask[i, j] = 0
    return mask
