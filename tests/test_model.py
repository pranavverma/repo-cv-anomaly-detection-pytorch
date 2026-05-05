import torch
import pytest
from src.models.autoencoder import AnomalyAutoencoder


@pytest.fixture
def small_model():
    # base_filters=16 keeps the test fast without changing the architecture
    return AnomalyAutoencoder(in_channels=3, base_filters=16).eval()


def test_output_shape_matches_input(small_model):
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        out = small_model(x)
    assert out.shape == x.shape


def test_output_is_in_unit_range(small_model):
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        out = small_model(x)
    assert out.min().item() >= 0.0
    assert out.max().item() <= 1.0


def test_error_map_shape(small_model):
    x = torch.randn(1, 3, 128, 128)
    emap = small_model.reconstruction_error_map(x)
    assert emap.shape == (1, 1, 128, 128)


def test_error_map_is_nonnegative(small_model):
    x = torch.randn(1, 3, 128, 128)
    emap = small_model.reconstruction_error_map(x)
    assert emap.min().item() >= 0.0


def test_encoder_spatial_output(small_model):
    # 4 stride-2 layers on 128×128 input should give 8×8 spatial maps
    x = torch.randn(4, 3, 128, 128)
    with torch.no_grad():
        z = small_model.encode(x)
    assert z.shape[0] == 4
    assert z.shape[2] == 8
    assert z.shape[3] == 8


def test_batch_size_one(small_model):
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        out = small_model(x)
    assert out.shape == (1, 3, 128, 128)
