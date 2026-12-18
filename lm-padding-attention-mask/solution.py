import numpy as np


def pad_batch(seqs: list[list[int]], pad_id: int, max_len: int | None = None, side: str = "right"):
    """Returns (ids, mask) integer arrays of shape (len(seqs), target_len)."""
    # TODO
    if side != "right" and side != "left":
        raise ValueError()
    if max_len is None:
        target = 0
        for seq in seqs:
            target = max(target, len(seq))
    else:
        target = max_len

    ids = []
    mask = []
    for seq in seqs:
        cur = seq[:target]
        res = target - len(cur)
        if side == "right":
            seq_cur = cur + [pad_id] * res
            mask_cur = [1] * (len(cur)) + [0] * res
        else:
            seq_cur =  [pad_id] * res + cur
            mask_cur = [0] * res + [1] * (len(cur)) 
        ids.append(seq_cur)
        mask.append(mask_cur)
    return np.asarray(ids), np.asarray(mask)
