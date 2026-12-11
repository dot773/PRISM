"""Fixed DCT patch ranking used by the patch-wise contrastive term L_con.

Patch tokens are ranked by a fixed, band-area-normalized DCT score; the
top half (``num_select_rate=0.5``) forms the positive set and the remainder
the negative set. FAA (``networks/faa.py``) uses its own unnormalized score.
"""

import torch
import torch.nn as nn
import numpy as np


def DCT_mat(size):
    m = [[(np.sqrt(1. / size) if i == 0 else np.sqrt(2. / size))
          * np.cos((j + 0.5) * np.pi * i / size) for j in range(size)]
         for i in range(size)]
    return m


def generate_filter(start, end, size):
    return [[0. if i + j > end or i + j < start else 1. for j in range(size)]
            for i in range(size)]


class Filter(nn.Module):
    """Fixed anti-diagonal band mask, optionally normalized by band area."""

    def __init__(self, size, band_start, band_end, norm=False):
        super(Filter, self).__init__()
        self.base = nn.Parameter(
            torch.tensor(generate_filter(band_start, band_end, size)),
            requires_grad=False,
        )
        self.norm = norm
        if norm:
            self.ft_num = nn.Parameter(
                torch.sum(torch.tensor(generate_filter(band_start, band_end, size))),
                requires_grad=False,
            )

    def forward(self, x):
        if self.norm:
            return x * self.base / self.ft_num
        return x * self.base


class DCTPatches(nn.Module):
    """Return top-half and remaining patch indices under the fixed DCT score."""

    def __init__(self, window_size=14, stride=14, grade_N=6, num_select_rate=0.5):
        super().__init__()
        self.window_size = window_size
        self.stride = stride
        self.grade_N = grade_N

        # Orthonormal DCT-II matrix and its transpose.
        self._DCT_patch = nn.Parameter(
            torch.tensor(DCT_mat(window_size)).float(), requires_grad=False
        )
        self._DCT_patch_T = nn.Parameter(
            torch.transpose(torch.tensor(DCT_mat(window_size)).float(), 0, 1),
            requires_grad=False,
        )

        self.unfold = nn.Unfold(kernel_size=window_size, stride=stride)

        self.grade_filters = nn.ModuleList([
            Filter(window_size,
                   int(window_size * 2. / grade_N * i),
                   int(window_size * 2. / grade_N * (i + 1)),
                   norm=True)
            for i in range(grade_N)
        ])

        self.num_select_rate = num_select_rate

    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device

        num_select = int((H // self.window_size) * (W // self.window_size)
                         * self.num_select_rate)
        # Split into non-overlapping patches: (B, C*K*K, L).
        patches = self.unfold(x)
        L = patches.shape[-1]

        K = self.window_size
        patches_reshaped = patches.permute(0, 2, 1).reshape(B * L, C, K, K)

        dct_patches = torch.matmul(
            self._DCT_patch, torch.matmul(patches_reshaped, self._DCT_patch_T)
        )

        # Band-weighted log-magnitude score per patch.
        grade = torch.zeros(B * L, device=device)
        w, k_weight = 1, 2
        for i in range(self.grade_N):
            _x = torch.abs(dct_patches)
            _x = torch.log(_x + 1)
            _x = self.grade_filters[i](_x)
            _x = torch.sum(_x, dim=(1, 2, 3))
            grade += w * _x
            w *= k_weight

        grade = grade.view(B, L)

        _, topk_indices = torch.topk(grade, k=num_select, dim=1)  # (B, n)
        all_indices = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
        mask = torch.zeros((B, L), dtype=torch.bool, device=device)
        mask.scatter_(1, topk_indices, True)
        remaining_indices = all_indices[~mask].view(B, L - num_select)

        return topk_indices, remaining_indices
