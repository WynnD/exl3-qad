import pytest
import torch

from exl3_qad.hadamard import (
    get_hadamard_matrix,
    preapply_had_l,
    preapply_had_r,
    reconstruct_w0,
)


@pytest.mark.parametrize("dim", [1, 2, 16, 128])
def test_get_hadamard_matrix_orthogonal(dim):
    h = get_hadamard_matrix(dim, torch.device("cpu"), torch.float32)
    assert h.shape == (dim, dim)
    assert h.dtype == torch.float32
    eye = torch.eye(dim)
    assert torch.allclose(h @ h.T, eye, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h, h.T, atol=1e-6)


def test_hadamard_cache_and_validation():
    h1 = get_hadamard_matrix(16, torch.device("cpu"), torch.float32)
    h2 = get_hadamard_matrix(16, "cpu", torch.float32)
    assert h1 is h2
    with pytest.raises(ValueError):
        get_hadamard_matrix(12)
    with pytest.raises(ValueError):
        get_hadamard_matrix(0)


def test_preapply_had_left_right_involutions():
    torch.manual_seed(0)
    x = torch.randn(32, 48, dtype=torch.float32)
    y = preapply_had_l(x, had_dim=16)
    z = preapply_had_l(y, had_dim=16)
    assert y.shape == x.shape
    assert torch.allclose(z, x, atol=1e-5, rtol=1e-5)

    xr = torch.randn(32, 48, dtype=torch.float32)
    yr = preapply_had_r(xr, had_dim=16)
    zr = preapply_had_r(yr, had_dim=16)
    assert yr.shape == xr.shape
    assert torch.allclose(zr, xr, atol=1e-5, rtol=1e-5)


def test_preapply_preserves_dtype_and_3d_shapes():
    torch.manual_seed(1)
    x = torch.randn(16, 16, 8, dtype=torch.float32).to(torch.float16)
    yl = preapply_had_l(x, had_dim=16)
    yr = preapply_had_r(x, had_dim=16)
    assert yl.shape == x.shape and yl.dtype == torch.float16
    assert yr.shape == x.shape and yr.dtype == torch.float16


def test_preapply_non_divisible_raises():
    with pytest.raises(ValueError):
        preapply_had_l(torch.randn(30, 16), had_dim=16)
    with pytest.raises(ValueError):
        preapply_had_r(torch.randn(16, 30), had_dim=16)


def test_reconstruct_w0_matches_composition():
    torch.manual_seed(2)
    w_inner = torch.randn(32, 48, dtype=torch.float32)
    w0 = reconstruct_w0(w_inner, had_k=16, had_n=16)
    manual = preapply_had_r(preapply_had_l(w_inner, 16), 16)
    assert w0.shape == w_inner.shape
    assert torch.allclose(w0, manual, atol=1e-6)
