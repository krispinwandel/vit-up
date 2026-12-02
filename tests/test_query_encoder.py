import pytest
import torch
from peft import LoraConfig, get_peft_model

from conftest import FakeBackbone
from vit_up.checkpoint import upgrade_config
from vit_up.inference import ViTUpWrapper
from vit_up.model import ViTUp
from vit_up.model.query_encoder import _axis, embed_upsampled

# (patch size, grid, input height, input width, conv path expected)
CASES = [
    (16, 8, 64, 64, True),    # 8x ratio, like 448 -> 3584
    (16, 8, 32, 32, True),    # like 896 -> 3584 relative to the grid
    (16, 8, 48, 80, True),    # non-square, integer ratio on both axes
    (16, 8, 50, 50, False),   # fractional ratio
    (16, 8, 45, 70, False),   # fractional, non-square
    (16, 8, 64, 50, False),   # integer on y only
    (14, 8, 64, 64, True),    # 14 px patches, integer ratio
    (14, 8, 50, 36, False),   # 14 px patches, fractional (as DINOv2 at 448 or 896 px -> 3584 px)
    (16, 8, 200, 300, False), # larger than the upsampled image: downsampling
    (16, 8, 47, 61, False),   # odd sizes: every patch column is its own group
    (16, 8, 10, 13, False),   # tiny input
]


def _backbone(patch, dim=24):
    torch.manual_seed(0)
    return FakeBackbone(dim=dim, n_layers=2, patch_size=patch)


@pytest.mark.parametrize("patch, grid, height, width, conv", CASES)
def test_fold_matches_upsample_then_embed(patch, grid, height, width, conv):
    backbone = _backbone(patch)
    images = torch.randn(2, 3, height, width)
    assert (_axis(height, grid * patch, patch, images.device)[3] is not None
            and _axis(width, grid * patch, patch, images.device)[3] is not None) == conv
    with torch.no_grad():
        reference = embed_upsampled(backbone.double(), images.double(), grid, fold=False)
        backbone.float()
        folded = embed_upsampled(backbone, images, grid, fold=True)
    assert folded.shape == (2, 24, grid, grid) and folded.is_contiguous()
    torch.testing.assert_close(folded.double(), reference.double(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("patch, grid, height, width, conv", CASES[::2])
@pytest.mark.parametrize("lora", [False, True])
def test_fold_gradients(patch, grid, height, width, conv, lora):
    backbone = _backbone(patch).double()
    if lora:
        backbone = get_peft_model(backbone, LoraConfig(target_modules=["patch_embed"], r=2, init_lora_weights=False))
    images = torch.randn(2, 3, height, width, dtype=torch.float64, requires_grad=True)
    params = [images] + [p for p in backbone.parameters() if p.requires_grad and p.ndim > 0]
    target = torch.randn(2, 24, grid, grid)

    def grads(fold):
        out = embed_upsampled(backbone, images, grid, fold=fold).double()
        return torch.autograd.grad((out * target).sum(), params, allow_unused=True)

    for folded, reference in zip(grads(True), grads(False)):
        if reference is None:
            assert folded is None or folded.abs().max() == 0
        else:
            torch.testing.assert_close(folded, reference, rtol=1e-4, atol=1e-4)


def test_fold_reads_lora_adapters():
    backbone = get_peft_model(_backbone(16), LoraConfig(target_modules=["patch_embed"], r=2, init_lora_weights=False))
    images = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(embed_upsampled(backbone, images, 8), embed_upsampled(backbone, images, 8, False),
                                   rtol=1e-4, atol=1e-4)
        with backbone.disable_adapter():
            plain = embed_upsampled(backbone, images, 8)
        assert (plain - embed_upsampled(backbone, images, 8)).abs().max() > 1e-3


@pytest.mark.parametrize("size", [(64, 64), (50, 70)])
def test_vit_up_fold_matches_unfolded(backbone, size):
    torch.manual_seed(0)
    folded = ViTUp(dim=32, num_heads=2, layer_indices=[0, 2, 4, 6, 8, 10, 12], query_embd_grid_size=8)
    unfolded = ViTUp(dim=32, num_heads=2, layer_indices=[0, 2, 4, 6, 8, 10, 12], query_embd_grid_size=8, fold=False)
    unfolded.load_state_dict(folded.state_dict())
    images, queries = torch.randn(2, 3, *size), torch.rand(2, 30, 2)
    for a, b in zip(folded(queries, folded.encode(images, backbone, 4)),
                    unfolded(queries, unfolded.encode(images, backbone, 4))):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


def test_cached_keys_values_match_on_the_fly(vit_up, backbone):
    cache = vit_up.encode(torch.randn(2, 3, 64, 64), backbone)
    queries = torch.rand(2, 25, 2)
    on_the_fly = {k: v for k, v in cache.items() if k != "keys_values"}
    for a, b in zip(vit_up(queries, cache), vit_up(queries, on_the_fly)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_cached_keys_values_backpropagate_through_chunks(vit_up, backbone):
    images = torch.randn(1, 3, 64, 64)
    queries = torch.rand(1, 12, 2)
    grads = []
    for split in (False, True):
        vit_up.zero_grad()
        cache = vit_up.encode(images, backbone)
        chunks = queries.split(4, dim=1) if split else [queries]
        for i, chunk in enumerate(chunks):
            vit_up(chunk, cache)[-1].sum().backward(retain_graph=i < len(chunks) - 1)
        grads.append([p.grad.clone() for p in vit_up.parameters() if p.grad is not None])
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_backbone_runs_on_the_feature_grid(vit_up, backbone):
    cache = vit_up.encode(torch.randn(1, 3, 100, 60), backbone, ft_grid_size=3)
    assert cache["hidden_states"][0].shape[1:3] == (3, 3)
    assert cache["patch_embeddings"].shape[-2:] == (8, 8)


def test_legacy_config_upgrade():
    config = {"image_size": 896, "vit_up": {"dim": 384}}
    upgrade_config(config, patch_size=16)
    assert config == {"ft_grid_size": 56, "vit_up": {"dim": 384, "query_embd_grid_size": 224}}
    config = {"image_size": 448, "vit_up": {"query_embd_grid_size": 100}}
    assert upgrade_config(config, patch_size=14) == {"ft_grid_size": 32, "vit_up": {"query_embd_grid_size": 100}}


def test_wrapper_caps_large_inputs():
    wrapper = ViTUpWrapper.__new__(ViTUpWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.device, wrapper.image_size_max = torch.device("cpu"), 896
    assert wrapper._prepare(torch.rand(3, 1000, 2000)).shape == (1, 3, 448, 896)
    small = torch.rand(1, 3, 480, 640)
    assert torch.equal(wrapper._prepare(small), small)
