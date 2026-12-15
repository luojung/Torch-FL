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

"""Runtime integration tests for Hygon SparsePrivateUse1 FlagGems COO ops."""

import pytest
import torch
import torch_fl  # noqa: F401


def _require_flagos_dcu():
    if not hasattr(torch, "flagos") or not torch.flagos.is_available():
        pytest.skip("FlagOS DCU device required")


def test_sparse_coo_coalesce_and_to_dense():
    _require_flagos_dcu()
    idx = torch.tensor([[0, 1, 0], [1, 2, 1]], dtype=torch.long)
    val = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    ref_sp = torch.sparse_coo_tensor(idx, val, (2, 3))
    ref_c = ref_sp.coalesce()
    ref_d = ref_c.to_dense()

    sp = torch.sparse_coo_tensor(
        idx.to("flagos:0"), val.to("flagos:0"), (2, 3), device="flagos:0"
    )
    c = sp.coalesce()
    assert c.is_coalesced()
    torch.testing.assert_close(c.indices().cpu(), ref_c.indices(), atol=0, rtol=0)
    torch.testing.assert_close(c.values().cpu(), ref_c.values(), atol=0, rtol=0)
    torch.testing.assert_close(c.to_dense().cpu(), ref_d, atol=0, rtol=0)
    torch.testing.assert_close(sp.to_dense().cpu(), ref_d, atol=0, rtol=0)


def test_sparse_coo_dense_mm_and_spgemm():
    _require_flagos_dcu()
    i1 = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    v1 = torch.tensor([2.0, 3.0], dtype=torch.float32)
    i2 = torch.tensor([[1, 2], [0, 1]], dtype=torch.long)
    v2 = torch.tensor([4.0, 5.0], dtype=torch.float32)
    dense = torch.randn(3, 4, dtype=torch.float32)

    s1_c = torch.sparse_coo_tensor(i1, v1, (2, 3)).coalesce()
    s2_c = torch.sparse_coo_tensor(i2, v2, (3, 2)).coalesce()
    ref_mm = torch.sparse.mm(s1_c, dense)
    ref_spgemm = torch.ops.aten._sparse_sparse_matmul(s1_c, s2_c).to_dense()

    s1_d = torch.sparse_coo_tensor(
        i1.to("flagos:0"), v1.to("flagos:0"), (2, 3), device="flagos:0"
    )
    s2_d = torch.sparse_coo_tensor(
        i2.to("flagos:0"), v2.to("flagos:0"), (3, 2), device="flagos:0"
    )
    out_mm = torch.sparse.mm(s1_d, dense.to("flagos:0")).cpu()
    out_spgemm = torch.ops.aten._sparse_sparse_matmul(s1_d, s2_d).to_dense().cpu()

    torch.testing.assert_close(out_mm, ref_mm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_spgemm, ref_spgemm, atol=1e-5, rtol=1e-5)
