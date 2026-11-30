# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hygon regression coverage for Warp operator and compiler failures."""

import math

import pytest
import torch

import torch_fl
from torch_fl import _platform

DEVICE = "flagos:0"
pytestmark = [
    pytest.mark.dcu,
    pytest.mark.flaggems_python,
    pytest.mark.skipif(_platform.build_info().vendor != "hygon", reason="Hygon only"),
]


def test_fp64_fill_uses_all_64_bits():
    expected = torch.empty((3, 2), dtype=torch.float64)
    for value in (5.000001, -0.0, 1.0e-300, math.inf, -math.inf):
        expected.fill_(value)
        actual = torch.empty((2, 3), dtype=torch.float64, device=DEVICE).t()
        for scalar in (
            value,
            torch.tensor(value, dtype=torch.float64),
            torch.tensor(value, dtype=torch.float64, device=DEVICE),
        ):
            actual.fill_(scalar)
            torch.testing.assert_close(
                actual.cpu().contiguous().view(torch.int64),
                expected.view(torch.int64),
                rtol=0,
                atol=0,
            )


def test_inductor_igamma_uses_triton_schedule():
    def gammainc(x):
        return torch.special.gammainc(x, x + 1.0)

    cpu = torch.tensor([0.2, 0.4, 0.6, 0.8])
    actual = torch.compile(gammainc, fullgraph=True)(cpu.to(DEVICE))
    torch.testing.assert_close(actual.cpu(), gammainc(cpu))


def test_single_item_profiler_event():
    keys = {"aten::item", "aten::_local_scalar_dense"}
    for val in (17, True, 5.000001, 2 + 3j):
        x = torch.tensor(val, device=DEVICE)
        expected = torch.tensor(val).item()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            actual = x.item()
        assert actual == expected
        counts = {e.key: e.count for e in prof.key_averages() if e.key in keys}
        assert counts == dict.fromkeys(keys, 1)


def test_dynamo_cuda_device_properties():
    def add_sms(x):
        props = torch.cuda.get_device_properties(x.device.index)
        return x + props.multi_processor_count

    compiled = torch.compile(add_sms, backend="eager", fullgraph=True)
    for index in range(min(2, torch_fl.flagos.device_count())):
        x = torch.zeros(1, device=f"flagos:{index}")
        with torch_fl.flagos.device(DEVICE):
            torch.testing.assert_close(compiled(x), add_sms(x))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_complex_mul_and_device_storage_alias(dtype):
    a_ref = torch.tensor([1 - 1j, 3 + 1j, 2 + 3j, -1j], dtype=dtype)[::2]
    b_ref = torch.tensor([4 + 5j, 1 - 2j], dtype=dtype)
    a = a_ref.contiguous().repeat_interleave(2).to(DEVICE)[::2]
    b = b_ref.to(DEVICE)
    real = torch.view_as_real(a)
    assert real.device == a.device and real.data_ptr() == a.data_ptr()
    assert real.stride() == (4, 1)
    torch.testing.assert_close(real.cpu(), torch.view_as_real(a_ref))
    for x, ref in (
        (b, b_ref),
        (b.conj(), b_ref.conj()),
        (b.conj().resolve_conj(), b_ref.conj().resolve_conj()),
    ):
        torch.testing.assert_close((a * x).cpu(), a_ref * ref, atol=0, rtol=0)


def test_randn_generator_replay_and_isolation():
    kwargs = dict(device=DEVICE, dtype=torch.float64)
    gen = torch.Generator(device=DEVICE).manual_seed(17)
    default_before = torch_fl.flagos.get_rng_state(DEVICE).clone()
    initial = gen.get_state().clone()
    first = torch.randn(64, generator=gen, **kwargs)
    second = torch.randn(64, generator=gen, **kwargs)
    assert first.device == torch.device(DEVICE) and first.dtype == torch.float64
    assert torch.isfinite(first.cpu()).all() and not torch.equal(
        first.cpu(), second.cpu()
    )
    gen.set_state(initial)
    assert torch.equal(torch.randn(64, generator=gen, **kwargs).cpu(), first.cpu())
    saved = gen.get_state().clone()
    assert torch.randn(0, generator=gen, **kwargs).numel() == 0
    assert torch.equal(gen.get_state(), saved)
    with pytest.raises(RuntimeError, match="Expected a generator"):
        torch.randn(4, generator=torch.Generator(), **kwargs)
    assert torch.equal(torch_fl.flagos.get_rng_state(DEVICE), default_before)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float16, torch.float32])
def test_inductor_serializes_flaggems_scan(dtype):
    from flag_gems.ops.cumsum import reduce_then_scan_root_scan_kernel_row

    def scan(x):
        out = torch.empty_like(x)
        reduce_then_scan_root_scan_kernel_row[(1,)](x, out, 128, 128)
        return out

    x = torch.ones(128, dtype=dtype, device=DEVICE)
    expected = torch.cumsum(torch.ones(128, dtype=dtype), 0, dtype=dtype)
    for actual in (scan(x), torch.compile(scan, fullgraph=True)(x)):
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("k", [128, 9841])
@pytest.mark.parametrize("transpose", [False, True])
def test_fp64_bmm_with_scalar_expansion(k, transpose):
    cpu_a = torch.arange(3 * k, dtype=torch.float64).reshape(1, k, 3).transpose(1, 2)
    a = cpu_a.transpose(1, 2).contiguous().to(DEVICE).transpose(1, 2)
    if not transpose:
        a = a.contiguous()
    cpu_b = torch.tensor(1.25, dtype=torch.float64)
    b = cpu_b.to(DEVICE).expand(1, k, 3)
    assert b.stride() == (0, 0, 0)
    actual = torch.bmm(a, b).cpu()
    expected = torch.bmm(cpu_a, cpu_b.expand(1, k, 3))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
