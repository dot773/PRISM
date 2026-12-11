import torch
import torch.nn as nn
import numpy as np


def DCT_mat(size):
    m = [[(np.sqrt(1./size) if i == 0 else np.sqrt(2./size)) * np.cos((j + 0.5) * np.pi * i / size) for j in range(size)] for i in range(size)]
    return m


def generate_filter(start, end, size):
    return [[0. if i + j > end or i + j < start else 1. for j in range(size)] for i in range(size)]


class FrequencyArtifactAttention(nn.Module):

    def __init__(self, patch_size=14, grade_N=6):
        super().__init__()
        self.patch_size = patch_size
        self.grade_N = grade_N

        self._DCT_patch = nn.Parameter(
            torch.tensor(DCT_mat(patch_size)).float(), requires_grad=False
        )
        self._DCT_patch_T = nn.Parameter(
            torch.transpose(torch.tensor(DCT_mat(patch_size)).float(), 0, 1),
            requires_grad=False
        )

        self.unfold = nn.Unfold(kernel_size=patch_size, stride=patch_size)

        self.grade_filters = nn.ParameterList([
            nn.Parameter(
                torch.tensor(generate_filter(
                    int(patch_size * 2. / grade_N * i),
                    int(patch_size * 2. / grade_N * (i + 1)),
                    patch_size
                )).float(),
                requires_grad=False
            )
            for i in range(grade_N)
        ])

        self.temperature = nn.Parameter(torch.tensor(20.0))
        self.gate = nn.Parameter(torch.tensor(-2.0))  # sigmoid(-2) ≈ 0.12, start near identity

    def compute_frequency_scores(self, images):
        B, C, H, W = images.shape
        device = images.device

        patches = self.unfold(images)
        L = patches.shape[-1]
        K = self.patch_size

        patches_reshaped = patches.permute(0, 2, 1).reshape(B * L, C, K, K)

        dct_patches = torch.matmul(
            self._DCT_patch, torch.matmul(patches_reshaped, self._DCT_patch_T)
        )

        grade = torch.zeros(B * L, device=device)
        w, k_weight = 1, 2
        for i in range(self.grade_N):
            _x = torch.abs(dct_patches)
            _x = torch.log(_x + 1)
            _x = _x * self.grade_filters[i]
            _x = torch.sum(_x, dim=(1, 2, 3))
            grade += w * _x
            w *= k_weight

        grade = grade.view(B, L)
        return grade

    def forward(self, images, patch_tokens, cls_feature, visual_proj):
        """
        Args:
            images: (B, 3, 224, 224) raw input images
            patch_tokens: (B, L, D) ViT patch tokens before projection, D=1024
            cls_feature: (B, embed_dim) CLS token after ln_post + proj, embed_dim=768
            visual_proj: the visual.proj matrix (D, embed_dim) = (1024, 768)
        Returns:
            fused_feature: (B, embed_dim) frequency-aware fused feature
            attention_weights: (B, L) for visualization
        """
        scores = self.compute_frequency_scores(images)

        # Normalize scores to zero mean per sample for stable softmax
        scores = scores - scores.mean(dim=1, keepdim=True)
        attention_weights = torch.softmax(scores / self.temperature, dim=1)

        artifact_feature = torch.bmm(
            attention_weights.unsqueeze(1), patch_tokens
        ).squeeze(1)

        artifact_feature = artifact_feature @ visual_proj

        gate = torch.sigmoid(self.gate)
        fused_feature = gate * artifact_feature + (1 - gate) * cls_feature

        return fused_feature, attention_weights
