"""Condition the Mamba input write on observed skeletal geometry."""

from torch import nn
from torch.nn import functional as F
import torch

from state_ablation import prepare_scan, run_scan


# NTU joint numbering (one-based). Spine Shoulder (21) has no parent.
NTU_PARENTS = (2, 21, 21, 3, 21, 5, 6, 7, 21, 9, 10, 11, 1,
               13, 14, 15, 1, 17, 18, 19, 21, 23, 8, 25, 12)
ROOT = 20
EPS = 1e-4


class GeometryWrite(nn.Module):
    """Learn positive per-joint attenuation rates with the action loss."""

    def __init__(self):
        super().__init__()
        self.register_buffer('parents', torch.tensor(NTU_PARENTS) - 1, persistent=False)
        self.register_buffer('bones', torch.arange(25) != ROOT, persistent=False)
        # softplus(0.54132485) = 1. Consistent poses therefore start near a unit write.
        self.raw_rate = nn.Parameter(torch.full((25,), 0.54132485))

    @torch.no_grad()
    def geometry(self, coordinates, reference_mask=None):
        poses = coordinates.reshape(*coordinates.shape[:2], 25, 3)
        valid = coordinates.ne(0).any(dim=-1)
        reference = valid if reference_mask is None else valid & reference_mask
        lengths = (poses - poses.index_select(2, self.parents)).norm(dim=-1)
        available = reference[..., None] & (lengths > EPS)
        # Lower masked median per joint and clip. Padding and estimates never vote.
        count = available.sum(dim=1, keepdim=True)
        sorted_lengths = lengths.masked_fill(~available, torch.inf).sort(dim=1).values
        normal = sorted_lengths.gather(1, ((count - 1).clamp_min(0) // 2))
        normal = torch.where(count > 0, normal, 1.)
        error = (lengths.clamp_min(EPS).log() - normal.clamp_min(EPS).log()).abs()
        error = torch.where(count > 0, error, 0.).clamp_max(4.)
        has_reference = (count > 0) & self.bones
        root_error = (error * has_reference).sum(dim=-1, keepdim=True) / has_reference.sum(
            dim=-1, keepdim=True).clamp_min(1)
        error = torch.where(self.bones, error, root_error)
        return error, valid

    def strengths(self, coordinates, reference_mask=None):
        error, valid = self.geometry(coordinates, reference_mask)
        weights = torch.exp(-F.softplus(self.raw_rate) * error)
        return weights.masked_fill(~valid[..., None], 0.)

    def scan(self, mamba, tokens, strengths):
        current, delta, write, read, gate = prepare_scan(mamba, tokens)
        # GCN-Mamba scans the T positions of each joint before moving to the next.
        strength = strengths.transpose(1, 2).reshape(tokens.size(0), -1)
        return run_scan(mamba, current, delta, write * strength[:, None, :], read, gate)

    def forward(self, mamba, tokens, coordinates, reference_mask=None):
        return self.scan(mamba, tokens, self.strengths(coordinates, reference_mask))
