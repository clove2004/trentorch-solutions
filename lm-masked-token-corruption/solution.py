import numpy as np


def mask_tokens(ids: np.ndarray, mask_id: int, vocab_size: int, special_ids: set, rng: np.random.RandomState, mask_prob: float = 0.15):
    """Returns (inputs, labels) with BERT-style 80/10/10 corruption; labels are -100 where not chosen."""
    # TODO
    N = len(ids)
    u = rng.random_sample(N)
    choose_id = []
    for i in range (N):
        if u[i] < mask_prob and ids[i] not in special_ids:
            choose_id.append(i)
    num_chosen = len(choose_id)
    r = rng.random_sample(num_chosen)
    rand_tokens = rng.randint(0, vocab_size, size=num_chosen)
    input = ids.copy()
    labels = np.full(input.shape, -100)
    for i in range (N):
        if i not in choose_id:
            continue 
        idx = None
        for j in range (num_chosen):
            if choose_id[j] == i:
                idx = j
                break
        labels[i] = input[i]
        if r[idx] < 0.8:
            input[i] = mask_id 
        elif r[idx] < 0.9:
            input[i] = rand_tokens[idx]
    return input, labels
