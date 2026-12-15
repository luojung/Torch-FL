# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""DCU regression for the FP32 statistics expected by mixed LayerNorm backward."""

import pytest

import torch_fl
import torch
import torch.nn.functional as F
from integration.ops.backend_conf import routed_backend_or_none


DEVICE = torch.device("flagos:0")
pytestmark = [
    pytest.mark.dcu,
    pytest.mark.flaggems_python,
    pytest.mark.skipif(
        torch_fl._platform.build_info().vendor != "hygon", reason="Hygon only"
    ),
]


@pytest.mark.parametrize(
    "dtype,shape,normalized_shape,weight,bias",
    [
        pytest.param(torch.float16, (2, 2048), (2048,), True, False, id="fp16-repro"),
        pytest.param(torch.bfloat16, (2, 3, 16), (3, 16), True, True, id="bf16-rank3"),
        pytest.param(torch.float16, (2, 3, 16), (16,), False, True, id="bias-only"),
        pytest.param(torch.float16, (0, 16), (16,), True, False, id="empty-rows"),
        pytest.param(torch.float16, (2, 0), (0,), True, False, id="empty-width"),
    ],
)
def test_mixed_layernorm_preserves_statistics_and_backward(
    dtype, shape, normalized_shape, weight, bias
):
    rng = torch.Generator().manual_seed(0)
    source = torch.randn(shape, dtype=dtype, generator=rng)
    gamma = torch.randn(normalized_shape, generator=rng) if weight else None
    beta = torch.randn(normalized_shape, generator=rng) if bias else None
    host = (source, gamma, beta)
    device = tuple(value.to(DEVICE) if value is not None else None for value in host)

    expected = torch.native_layer_norm(source, normalized_shape, gamma, beta, 1e-5)
    activation, mean, rstd = torch.native_layer_norm(
        device[0], normalized_shape, device[1], device[2], 1e-5
    )
    assert activation.dtype == dtype
    assert mean.dtype == rstd.dtype == torch.float32
    for result, reference in zip((activation, mean, rstd), expected, strict=True):
        assert result.device == DEVICE
        if result.dtype == torch.float32:
            torch.testing.assert_close(
                result.cpu(), reference, rtol=2e-5, atol=3e-6, equal_nan=True
            )
        else:
            torch.testing.assert_close(result.cpu(), reference)

    # The reference CPU backward uses weight to select the statistics dtype.
    if weight and source.numel():
        grad = torch.ones_like(source)
        boxed = routed_backend_or_none("native_layer_norm_backward") == "boxing"
        # The CPU mixed kernel rounds affine-gradient partials to the input
        # dtype. The DTK boxing adapter uses an FP32 accumulation buffer.
        if boxed:
            host = (source.float(), gamma, beta)
        for values in (host, device):
            for value in values:
                if value is not None:
                    value.requires_grad_()
        expected = torch.autograd.grad(
            F.layer_norm(host[0], normalized_shape, host[1], host[2]),
            tuple(value for value in host if value is not None),
            grad.to(host[0].dtype),
        )
        if boxed:
            expected = (expected[0].to(dtype), *expected[1:])
        actual = torch.autograd.grad(
            F.layer_norm(device[0], normalized_shape, device[1], device[2]),
            tuple(value for value in device if value is not None),
            grad.to(DEVICE),
        )
        for result, reference in zip(actual, expected, strict=True):
            assert result.device == DEVICE
            if boxed and result.dtype == torch.float32:
                torch.testing.assert_close(
                    result.cpu(), reference, rtol=2e-5, atol=3e-6
                )
            else:
                torch.testing.assert_close(result.cpu(), reference)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_same_dtype_reduced_precision_layernorm_backward(dtype):
    """Ensure the mixed-affine DCU adapter does not intercept same-dtype FP16/BF16."""
    rng = torch.Generator().manual_seed(0)
    x_cpu = torch.randn(4, 32, dtype=dtype, generator=rng, requires_grad=True)
    w_cpu = torch.randn(32, dtype=dtype, generator=rng, requires_grad=True)
    b_cpu = torch.randn(32, dtype=dtype, generator=rng, requires_grad=True)
    y_cpu = F.layer_norm(x_cpu, (32,), w_cpu, b_cpu, 1e-5)
    y_cpu.sum().backward()

    x_dev = x_cpu.detach().to(DEVICE).requires_grad_(True)
    w_dev = w_cpu.detach().to(DEVICE).requires_grad_(True)
    b_dev = b_cpu.detach().to(DEVICE).requires_grad_(True)
    y_dev = F.layer_norm(x_dev, (32,), w_dev, b_dev, 1e-5)
    y_dev.sum().backward()

    assert x_dev.grad.dtype == dtype
    assert w_dev.grad.dtype == dtype
    assert b_dev.grad.dtype == dtype
    torch.testing.assert_close(y_dev.detach().cpu(), y_cpu.detach(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x_dev.grad.cpu(), x_cpu.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(w_dev.grad.cpu(), w_cpu.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(b_dev.grad.cpu(), b_cpu.grad, rtol=3e-2, atol=3e-2)
