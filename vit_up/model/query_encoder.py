"""ViT-Up's initial query features: the backbone's patch embeddings of the input image, bilinearly
upsampled to `grid_size * patch_size` pixels per side, sampled at the query coordinates.

Upsampling and patch embedding are both linear, and each upsampled patch depends on only a few
source pixels per axis, so the composition is computed directly on the input image (`fold=True`)
instead of building the large upsampled image (`fold=False`, e.g. 3584 x 3584 px).

Along one axis, with `patch_size * input_size / upsampled_size = p / q` in lowest terms, patches
t and t + q read the same weights of source windows p pixels apart:

- Integer ratio on both axes (q = 1, e.g. 448 or 896 px input, 3584 px upsampled, 16 px patches):
  one strided convolution with the folded kernel (4x4 stride 2 for 448 px, 6x6 stride 4 for
  896 px); replicate padding reproduces the upsampler's border clamping.
- Otherwise (e.g. 480 x 640 px, or 14 px patches): the image is upsampled along y at the patch
  rows only (a few source rows per patch row), then each group of patch columns that share
  their weights (about q + 2 groups: the q phases and the borders) is one strided convolution
  along x with the patch weights folded in.

Both are exact up to fp32 rounding. The interpolation weights come from `F.interpolate` itself,
and the effective patch kernel is read off the backbone by embedding one-hot patches, so LoRA
adapters are included and gradients reach them. The fold runs in fp32.
"""
import contextlib
import functools
from fractions import Fraction

import torch
import torch.nn.functional as F
from torch import nn


@functools.lru_cache(maxsize=64)
def _axis(in_size: int, up_size: int, patch: int, device: torch.device):
    """Interpolation geometry of one axis (float64 weights from F.interpolate).

    Returns (start, weights, (p, q, groups), conv):
        start (T,) first source pixel of each patch's window, weights (T, patch, K);
        p / q: patch_size * in_size / up_size in lowest terms;
        groups: [(first patch, count, first window start, kernel (patch, K))], each a run of
            patches t, t + q, ... sharing a kernel, whose windows start p pixels apart;
        conv: (stride, pad_low, pad_high, kernel) if one kernel serves every patch under
            replicate padding (integer ratio), else None.
    """
    if up_size % patch:
        raise ValueError(f"Upsampled size {up_size} is not a multiple of the patch size {patch}.")
    tokens = up_size // patch
    basis = torch.eye(in_size, dtype=torch.float64)[None]
    rows = F.interpolate(basis, size=up_size, mode="linear", align_corners=False)[0].T  # (up, in)
    rows = rows.reshape(tokens, patch, in_size)
    support = rows.abs().sum(1) > 0  # (T, in)
    first = support.float().argmax(1)
    last = in_size - 1 - support.flip(1).float().argmax(1)
    width = int((last - first).max()) + 1
    start = first.clamp(max=in_size - width)
    index = start[:, None] + torch.arange(width)
    weights = rows.gather(2, index[:, None].expand(-1, patch, -1))  # (T, P, K)

    ratio = Fraction(patch * in_size, up_size)
    step, period = ratio.numerator, ratio.denominator
    groups = []
    for phase in range(min(period, tokens)):
        members = range(phase, tokens, period)
        i = 0
        while i < len(members):
            j = i + 1
            while (j < len(members)
                   and int(start[members[j]]) - int(start[members[i]]) == step * (j - i)
                   and torch.allclose(weights[members[j]], weights[members[i]], rtol=0, atol=1e-12)):
                j += 1
            groups.append((members[i], j - i, int(start[members[i]]), weights[members[i]].to(device)))
            i = j

    conv = None
    if period == 1:
        middle = tokens // 2
        kernel = weights[middle]
        pad_low = step * middle - int(start[middle])
        pad_high = (tokens - 1) * step + width - in_size - pad_low
        if pad_low >= 0 and pad_high >= 0:
            # Expected rows of every patch under replicate padding; use the conv if they match.
            padded = (torch.arange(tokens)[:, None] * step + torch.arange(width) - pad_low).clamp(0, in_size - 1)
            expected = torch.zeros_like(rows).scatter_add_(
                2, padded[:, None].expand(-1, patch, -1), kernel.expand(tokens, -1, -1).contiguous())
            if torch.allclose(expected, rows, rtol=0, atol=1e-12):
                conv = (step, pad_low, pad_high, kernel.to(device))
    return start.to(device), weights.to(device), (step, period, groups), conv


@contextlib.contextmanager
def _ieee_convolutions():
    """Full fp32 convolutions (TF32 would round the probed patch kernel by ~1e-3)."""
    cudnn = torch.backends.cudnn
    conv = getattr(cudnn, "conv", None)
    if conv is not None and hasattr(conv, "fp32_precision"):
        target, attribute, value = conv, "fp32_precision", "ieee"
    else:
        target, attribute, value = cudnn, "allow_tf32", False
    previous = getattr(target, attribute)
    setattr(target, attribute, value)
    try:
        yield
    finally:
        setattr(target, attribute, previous)


def _patch_kernel(backbone: nn.Module, channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Effective (weight (C_out, C_in, P, P), bias (C_out,)) of backbone.embed_patches, read off
    by embedding one-hot patches; differentiable with respect to the backbone's (LoRA) weights."""
    patch = backbone.patch_size
    reference = next(backbone.parameters())
    count = channels * patch * patch
    dtype = torch.promote_types(reference.dtype, torch.float32)
    basis = torch.eye(count + 1, count, device=reference.device, dtype=dtype)
    basis = basis.reshape(count + 1, channels, patch, patch)
    with torch.autocast(reference.device.type, enabled=False), _ieee_convolutions():
        out = backbone.embed_patches(basis).reshape(count + 1, -1)
    bias = out[-1]
    return (out[:-1] - bias).T.reshape(-1, channels, patch, patch), bias


@functools.lru_cache(maxsize=64)
def _inverse_cached(order: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.tensor(order).argsort().to(device)


def _inverse(order: list[int], device: torch.device) -> torch.Tensor:
    """Indices that put outputs concatenated in `order` back into patch order."""
    return _inverse_cached(tuple(order), device)


def embed_upsampled(backbone: nn.Module, images: torch.Tensor, grid_size: int, fold: bool = True) -> torch.Tensor:
    """backbone.embed_patches(bilinear upsample of images to grid_size * patch_size px), as a
    contiguous channels-first (B, C, grid_size, grid_size) map (float32 when folded)."""
    patch = backbone.patch_size
    up_size = grid_size * patch
    if not fold:
        upsampled = F.interpolate(images, size=(up_size, up_size), mode="bilinear", align_corners=False)
        return backbone.embed_patches(upsampled).permute(0, 3, 1, 2).contiguous()

    batch, channels, height, width = images.shape
    start_y, weights_y, _, conv_y = _axis(height, up_size, patch, images.device)
    _, _, (step_x, period_x, groups_x), conv_x = _axis(width, up_size, patch, images.device)
    weight, bias = _patch_kernel(backbone, channels)
    weight, bias = weight.float(), bias.float()
    with torch.autocast(images.device.type, enabled=False):
        images = images.float()
        if conv_y is not None and conv_x is not None:
            (stride_y, low_y, high_y, kernel_y), (stride_x, low_x, high_x, kernel_x) = conv_y, conv_x
            folded = torch.einsum("ocuv,ua,vb->ocab", weight, kernel_y.float(), kernel_x.float())
            padded = F.pad(images, (low_x, high_x, low_y, high_y), mode="replicate")
            return F.conv2d(padded, folded, bias, stride=(stride_y, stride_x)).contiguous()

        # y: upsample the patch rows only: (B * T_y, C * P, 1, W), channel (c, row within the patch).
        rows = start_y[:, None] + torch.arange(weights_y.shape[2], device=images.device)
        rows = torch.einsum("tua,bctaw->btcuw", weights_y.float(), images[:, :, rows])
        rows = rows.reshape(batch * grid_size, channels * patch, 1, width)
        # x: one strided convolution per group of patch columns sharing a kernel.
        outputs, order = [], []
        for first, count, window, kernel in groups_x:
            folded = torch.einsum("ocuv,vb->ocub", weight, kernel.float()).flatten(1, 2)[:, :, None]
            span = rows[..., window:window + (count - 1) * step_x + kernel.shape[1]]
            outputs.append(F.conv2d(span, folded, stride=(1, step_x)))
            order.extend(range(first, first + count * period_x, period_x))
        out = torch.cat(outputs, dim=-1)[..., _inverse(order, images.device)]
        out = out + bias[:, None, None]  # (B * T_y, C_out, 1, T_x)
        return out.reshape(batch, grid_size, -1, grid_size).permute(0, 2, 1, 3).contiguous()


class QueryEncoder(nn.Module):
    """Initial query features: patch embeddings of the input image upsampled to a
    `grid_size` x `grid_size` patch grid, sampled bilinearly at the query coordinates.

    fold: compute the embedding map directly from the input image (exact, much cheaper; see the
    module docstring). False builds the upsampled image, for comparison.
    """

    def __init__(self, grid_size: int, fold: bool = True):
        super().__init__()
        self.grid_size, self.fold = grid_size, fold

    def encode(self, pixel_values: torch.Tensor, backbone: nn.Module) -> torch.Tensor:
        """(B, 3, H, W) -> (B, C, grid_size, grid_size) patch embedding map."""
        return embed_upsampled(backbone, pixel_values, self.grid_size, self.fold)

    def forward(self, queries: torch.Tensor, patch_embeddings: torch.Tensor) -> torch.Tensor:
        """(B, N, 2) normalized (x, y) queries -> (B, N, C)."""
        grid = (queries * 2.0 - 1.0).unsqueeze(2).to(patch_embeddings.dtype)
        q = F.grid_sample(patch_embeddings, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return q.squeeze(-1).transpose(1, 2)

    def extra_repr(self) -> str:
        return f"grid_size={self.grid_size}, fold={self.fold}"
