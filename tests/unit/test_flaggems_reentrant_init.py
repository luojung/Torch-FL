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

"""Unit coverage for deferred FlagGems post-import patching on re-entrant init.

When ``import flag_gems`` re-enters ``torch.flagos._lazy_init()`` on the same
thread (e.g. Hygon DCU ``patch_philox`` importing ``flag_gems`` ->
``TunedConfigLoader`` -> Triton ``get_current_device()`` -> ``_C._get_device()``),
``flag_gems`` is still halfway through ``__init__.py``
(``__spec__._initializing is True``). Applying post-import patches during that
window fails silently or gets overwritten by ``SpecOpRegistrar.apply()``.

These tests verify:
1. ``runtime.initialize()`` defers post-import patches while
   ``flag_gems.__spec__._initializing`` is True.
2. Once ``flag_gems`` finishes loading (``_initializing`` becomes False),
   ``runtime.apply_post_import_patches()`` installs every patch once.
3. Repeated calls to ``apply_post_import_patches()`` for the same loaded
   ``flag_gems`` module are no-ops (never double-register ``index_put_`` or
   re-spawn prewarm threads).
4. ``ops.patch_mean_last_dim()`` preserves a vendor backend's specialized
   ``_mean_last_dim_kernel`` instead of shadowing it with generic
   ``mean_dim_kernel``.
"""

import importlib.machinery
import sys
import types

from torch_fl.compat.flaggems import autotune, launch, ops, runtime


def _make_stub_flag_gems(initializing: bool) -> types.ModuleType:
    mod = types.ModuleType("flag_gems")
    spec = importlib.machinery.ModuleSpec(name="flag_gems", loader=None)
    spec._initializing = initializing
    mod.__spec__ = spec
    return mod


class TestReentrantFlagGemsInit:
    def test_initialize_defers_post_import_patches_while_importing(self, monkeypatch):
        mod = _make_stub_flag_gems(initializing=True)
        monkeypatch.setitem(sys.modules, "flag_gems", mod)
        monkeypatch.setattr(runtime, "_POST_IMPORT_PATCHED_MODULE", None)

        pre_calls = []
        patch_calls = []

        monkeypatch.setattr(
            runtime,
            "prepare_pre_import",
            lambda acc, alias: pre_calls.append((acc, alias)),
        )
        monkeypatch.setattr(
            autotune, "prewarm_triton_key", lambda acc: patch_calls.append("prewarm")
        )
        monkeypatch.setattr(
            autotune, "patch_tune_space", lambda acc: patch_calls.append("tune_space")
        )
        monkeypatch.setattr(
            ops, "align_device_identity", lambda: patch_calls.append("align_device")
        )
        monkeypatch.setattr(
            ops, "patch_vector_norm", lambda acc: patch_calls.append("vector_norm")
        )
        monkeypatch.setattr(
            ops,
            "patch_pow_scalar_square",
            lambda acc: patch_calls.append("pow_square"),
        )
        monkeypatch.setattr(
            ops, "patch_mean_last_dim", lambda acc: patch_calls.append("mean_last_dim")
        )
        monkeypatch.setattr(
            ops, "patch_index_put", lambda acc: patch_calls.append("index_put")
        )
        monkeypatch.setattr(
            ops,
            "register_sparse_coo_ops",
            lambda acc: patch_calls.append("sparse_coo"),
        )
        monkeypatch.setattr(
            launch,
            "patch_pointwise_dispatch",
            lambda acc: patch_calls.append("pointwise_dispatch"),
        )

        # Mid-import re-entrant initialize(): pre-import runs, post-import defers.
        runtime.initialize("hygon", False)
        assert pre_calls == [("hygon", False)]
        assert patch_calls == []
        assert runtime._POST_IMPORT_PATCHED_MODULE is None

        # Still mid-import: explicit apply_post_import_patches() stays deferred.
        assert runtime.apply_post_import_patches("hygon") is False
        assert patch_calls == []

        # Outer `import flag_gems` finishes -> _initializing becomes False.
        mod.__spec__._initializing = False
        assert runtime.apply_post_import_patches("hygon") is True
        assert patch_calls == [
            "prewarm",
            "tune_space",
            "align_device",
            "vector_norm",
            "pow_square",
            "mean_last_dim",
            "index_put",
            "sparse_coo",
            "pointwise_dispatch",
        ]

        # Idempotent at-most-once for the same flag_gems module object.
        assert runtime.apply_post_import_patches("hygon") is True
        assert len(patch_calls) == 9

    def test_stub_without_spec_is_treated_as_ready(self, monkeypatch):
        mod = types.ModuleType("flag_gems")
        monkeypatch.setitem(sys.modules, "flag_gems", mod)
        assert runtime._flag_gems_import_in_progress() is False


class TestMeanLastDimPreservesVendorKernel:
    def test_skips_when_vendor_module_has_specialized_last_dim_kernel(
        self, monkeypatch
    ):
        monkeypatch.setattr(runtime, "routes_to_flaggems", lambda: True)

        vendor_mod = types.ModuleType("_hygon.ops.mean")
        vendor_mod._mean_last_dim_kernel = object()

        def vendor_mean_dim(inp, dim=None, keepdim=False, *, dtype=None):
            return "vendor"

        vendor_mean_dim.__module__ = "_hygon.ops.mean"
        vendor_mod.mean_dim = vendor_mean_dim

        generic_mod = types.ModuleType("flag_gems.ops.mean")
        generic_mod.mean_dim_kernel = object()

        fg = types.ModuleType("flag_gems")
        fg.mean_dim = vendor_mean_dim
        fg_ops = types.ModuleType("flag_gems.ops")
        fg_ops.mean_dim = vendor_mean_dim

        for name, m in (
            ("flag_gems", fg),
            ("flag_gems.ops", fg_ops),
            ("flag_gems.ops.mean", generic_mod),
            ("_hygon.ops.mean", vendor_mod),
        ):
            monkeypatch.setitem(sys.modules, name, m)

        ops.patch_mean_last_dim("hygon")

        # Must preserve the vendor implementation rather than shadowing it.
        assert fg.mean_dim is vendor_mean_dim
        assert vendor_mod.mean_dim is vendor_mean_dim
        assert not getattr(fg.mean_dim, "_torch_fl_tiled_row_mean", False)


class TestVectorNormPatchesVendorOverride:
    def test_wraps_backend_published_vector_norm(self, monkeypatch):
        monkeypatch.setattr(runtime, "routes_to_flaggems", lambda: True)

        def vendor_vnorm(x, ord=2, dim=None, keepdim=False, dtype=None):
            return "vendor"

        def upstream_vnorm(x, ord=2, dim=None, keepdim=False, dtype=None):
            return "upstream"

        fg = types.ModuleType("flag_gems")
        fg.vector_norm = vendor_vnorm
        fg_ops = types.ModuleType("flag_gems.ops")
        fg_ops.vector_norm = upstream_vnorm
        fg_vn_mod = types.ModuleType("flag_gems.ops.vector_norm")
        fg_vn_mod.vector_norm = upstream_vnorm

        for name, m in (
            ("flag_gems", fg),
            ("flag_gems.ops", fg_ops),
            ("flag_gems.ops.vector_norm", fg_vn_mod),
        ):
            monkeypatch.setitem(sys.modules, name, m)

        ops.patch_vector_norm("hygon")

        assert getattr(fg.vector_norm, "_torch_fl_composite_l2", False) is True
        assert fg.vector_norm.__wrapped__ is vendor_vnorm
        assert getattr(fg_vn_mod.vector_norm, "_torch_fl_composite_l2", False) is True
        assert fg_vn_mod.vector_norm.__wrapped__ is upstream_vnorm
