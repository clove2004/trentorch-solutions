def normalized_expected_cost(
    fnr: float,
    fpr: float,
    pos_prior: float,
    cost_fn: float,
    cost_fp: float,
) -> float:
    """
    Drummond-Holte NEC = FNR * PC + FPR * (1 - PC), with
    PC = p C_FN / (p C_FN + (1 - p) C_FP). Raise ValueError for rates outside
    [0, 1], a prior outside (0, 1), or nonpositive costs.
    """
    if not (0 <= fnr <= 1) or not (0 <= fpr <= 1) or not (0 < pos_prior < 1) or not (cost_fn > 0 and cost_fp > 0):
        raise ValueError()
    PC = pos_prior*cost_fn/(pos_prior*cost_fn + (1 - pos_prior)*cost_fp)
    NEC = fnr*PC + fpr*(1 - PC)
    return NEC
