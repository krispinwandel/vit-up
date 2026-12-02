"""Feature extraction with a trained ViT-Up model."""
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from peft import PeftModel
from PIL import Image
from torch import nn

from vit_up import checkpoint
from vit_up.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from vit_up.utils import regular_grid


class ViTUpWrapper(nn.Module):
    """Query dense features from a ViT-Up checkpoint.

    Args:
        model: A release name (see `vit_up.checkpoint.RELEASES`) or a checkpoint directory.
        device: Inference device.
        use_bfloat16: Run under bf16 autocast. Weights and query coordinates stay fp32.
        ft_grid_size: Backbone feature grid in tokens per side; defaults to the checkpoint's
            (DINOv3: 28 = 448 px, DINOv2: 32 = 448 px; the g28_56 / g32_64 releases: 56 / 64 = 896 px).
        image_size_max: Inputs whose longer side exceeds this are downscaled (antialiased, keeping the
            aspect ratio) to match the training distribution: ViT-Up was trained on 896 px images.
            Smaller inputs are used as given. Never below the backbone resolution.
        query_chunk_size: Maximum number of queries decoded at once.
        compile: Compile the backbone and the ViT-Up decoder.
    """

    def __init__(self, model: str | Path = "dinov3_splus", device: str | None = None, use_bfloat16: bool = True,
                 ft_grid_size: int | None = None, image_size_max: int = 896, query_chunk_size: int | None = None,
                 compile: bool = True):
        super().__init__()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        vit_up, backbone, self.config = checkpoint.load(model)
        if isinstance(backbone, PeftModel):
            backbone = backbone.merge_and_unload(safe_merge=True)
        self.vit_up = vit_up.to(self.device).eval().requires_grad_(False)
        self.backbone = backbone.to(self.device).eval()
        if compile:
            self.backbone.compile()
            self.vit_up.compile()
        self.use_bfloat16 = use_bfloat16
        self.query_chunk_size = query_chunk_size
        self.feature_dim = self.config["vit_up"]["dim"]
        self.patch_size = self.backbone.patch_size
        self.ft_grid_size = ft_grid_size or self.config["ft_grid_size"]
        self.image_size_max = max(image_size_max, self.ft_grid_size * self.patch_size)
        self._cache = None
        self._pil_transform = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                                         T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])

    def _autocast(self):
        enabled = self.use_bfloat16 and self.device.type in ("cuda", "cpu")
        return torch.autocast(self.device.type, dtype=torch.bfloat16) if enabled else nullcontext()

    def _prepare(self, images: torch.Tensor | Image.Image) -> torch.Tensor:
        if isinstance(images, Image.Image):
            images = self._pil_transform(images)
        if images.ndim == 3:
            images = images.unsqueeze(0)
        images = images.to(self.device, torch.float32)
        height, width = images.shape[-2:]
        scale = self.image_size_max / max(height, width)
        if scale < 1:
            size = (max(1, round(height * scale)), max(1, round(width * scale)))
            images = F.interpolate(images, size=size, mode="bilinear", align_corners=False, antialias=True)
        return images

    @torch.no_grad()
    def encode(self, images: torch.Tensor | Image.Image) -> dict:
        """Encode images once into a cache that any number of `forward(cache=...)` calls reuse.

        Tensors must be ImageNet-normalized (B, 3, H, W) or (3, H, W). PIL images are normalized
        here. Inputs larger than `image_size_max` are downscaled; the backbone runs on the
        `ft_grid_size` grid.
        """
        with self._autocast():
            return self.vit_up.encode(self._prepare(images), self.backbone, self.ft_grid_size)

    def set_images(self, images: torch.Tensor | Image.Image) -> None:
        """Encode images and keep the cache; later calls without images or cache reuse it."""
        self._cache = self.encode(images)

    def _resolve_cache(self, images, cache) -> dict:
        if images is not None and cache is not None:
            raise ValueError("Pass images or a cache, not both.")
        if images is not None:
            self.set_images(images)
        cache = self._cache if cache is None else cache
        if cache is None:
            raise RuntimeError("Pass images or a cache, or call set_images first.")
        return cache

    @torch.no_grad()
    def forward(self, images: torch.Tensor | Image.Image | None = None, query_coords: torch.Tensor | None = None,
                query_chunk_size: int | None = None, return_all_layers: bool = False, cache: dict | None = None):
        """Features at normalized (x, y) query coordinates in [0, 1], shape (B, N, 2).

        Uses `images` (encoded and kept, as `set_images`), else `cache` (from `encode`), else the
        images of the last `set_images` call. Returns (B, N, C) last-layer features, or a list
        with one tensor per selected backbone layer when `return_all_layers=True`.
        """
        cache = self._resolve_cache(images, cache)
        query_coords = query_coords.to(self.device, torch.float32)
        chunk = query_chunk_size or self.query_chunk_size or query_coords.shape[1]
        with self._autocast():
            chunks = [self.vit_up(q, cache) for q in query_coords.split(chunk, dim=1)]
        layers = [torch.cat(layer, dim=1).float() for layer in zip(*chunks)]
        return layers if return_all_layers else layers[-1]

    def backbone_features(self, cache: dict | None = None) -> torch.Tensor:
        """Last-layer backbone features, (B, h, w, C), of `cache` or the current images."""
        return self._resolve_cache(None, cache)["hidden_states"][-1].float()

    @torch.no_grad()
    def dense(self, images: torch.Tensor | Image.Image | None = None, output_size: int = 448,
              query_chunk_size: int | None = None, cache: dict | None = None) -> torch.Tensor:
        """Features on a regular output_size x output_size grid of cell centers, shape (B, H, W, C)."""
        cache = self._resolve_cache(images, cache)
        batch = len(cache["patch_embeddings"])
        queries = regular_grid(output_size, self.device).reshape(1, -1, 2).expand(batch, -1, -1)
        features = self(query_coords=queries, cache=cache, query_chunk_size=query_chunk_size)
        return features.unflatten(1, (output_size, output_size))
