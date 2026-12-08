"""Token-level HI-OPD advantages for response rows from a rollout batch."""

import torch
from torch import Tensor


def advantages(
    old_logprobs: Tensor,
    teacher_logprobs: Tensor,
    response_mask: Tensor,
    normalized_credit: Tensor,
    valid_turns: Tensor,
    *,
    lam: float = 0.0,
    tau: float = 1.0,
    teacher_valid_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return (advantages, returns), with one credit per response row.

    Log probabilities and masks have shape [turn, token]. Credits and
    validity flags have shape [turn]. Padding and missing teacher scores
    are excluded by the effective token mask.
    """
    if not tau > 0:
        raise ValueError("tau must be positive")
    if old_logprobs.ndim != 2 or not (
        old_logprobs.shape == teacher_logprobs.shape == response_mask.shape
    ):
        raise ValueError("Log probabilities and response mask must share shape [turn, token]")
    if normalized_credit.shape != (old_logprobs.shape[0],) or valid_turns.shape != normalized_credit.shape:
        raise ValueError("Expected one credit and validity flag per turn")

    mask = response_mask.bool()
    if teacher_valid_mask is not None:
        if teacher_valid_mask.shape != mask.shape:
            raise ValueError("Teacher validity mask must have shape [turn, token]")
        mask = mask & teacher_valid_mask.to(mask)
    valid = valid_turns.to(device=old_logprobs.device, dtype=torch.bool)
    credit = torch.where(valid, normalized_credit.to(old_logprobs.device), 0.0)
    log_ratio = teacher_logprobs - old_logprobs
    if torch.any(credit):
        weight = 2 * torch.sigmoid(-credit / tau)
        result = (lam * credit[:, None] + weight[:, None] * log_ratio) * mask
    else:
        # Retain vanilla OPD's arithmetic and dtype when every credit is zero.
        result = (1.0 * log_ratio) * mask
    return result, result.clone()
