"""CPU unit tests verifying MARCJointHead permutation equivariance, masking, and loss."""

import pytest

torch = pytest.importorskip("torch")

from marc.joint_decision import MARCJointHead, MARCJointHeadConfig, compute_joint_loss

pytestmark = pytest.mark.cpu


def test_joint_head_strict_candidate_permutation_invariance():
    torch.manual_seed(0)
    head = MARCJointHead(MARCJointHeadConfig(backbone_hidden_size=64, shared_dim=32, num_heads=4, num_layers=2))
    head.eval()

    ctx = torch.randn(1, 64)
    cands = torch.randn(1, 4, 64)
    mask = torch.tensor([[True, True, True, False]])  # 4th slot is padding

    with torch.no_grad():
        out_orig = head(ctx, cands, mask)
        perm = torch.tensor([2, 0, 1, 3])
        out_perm = head(ctx, cands[:, perm, :], mask[:, perm])

    # Candidate probabilities and abstain probability must match within floating-point precision
    probs_orig_reordered = out_orig["calibrated_probs"][:, [2, 0, 1, 3, 4]]
    max_drift = (probs_orig_reordered - out_perm["calibrated_probs"]).abs().max().item()
    assert max_drift < 1e-5


def test_joint_loss_backward():
    head = MARCJointHead(MARCJointHeadConfig(backbone_hidden_size=32, shared_dim=16, num_heads=2, num_layers=1))
    ctx = torch.randn(2, 32)
    cands = torch.randn(2, 3, 32)
    mask = torch.ones(2, 3, dtype=torch.bool)

    out = head(ctx, cands, mask)
    losses = compute_joint_loss(
        out,
        target_choice_idx=torch.tensor([0, 3]),  # sample 0 picks cand 0, sample 1 abstains
        target_member_mask=torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),
        target_edge_adj=torch.zeros(2, 3, 3),
        cand_mask=mask,
    )
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
