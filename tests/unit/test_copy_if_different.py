# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression guard for CopyIfDifferent in FlagGems Python wrappers.

FlagGems in-place kernels (`mul_`, `sub_`, `div_`, `add_`, `relu_`, `hardtanh_`,
`scatter_add_`, etc.) mutate `self` directly and return it. Calling `self.copy_(result)`
unconditionally dispatches a redundant full-tensor DeviceToDevice copy (~150 us on
100 MB tensors on Hygon BW1101). `CopyIfDifferent` skips the copy when `src` already
aliases `dst` with the same device, dtype, shape, strides, and data pointer, and
preserves `dst.copy_(src)` whenever storage or layout differs.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HEADER = REPO_ROOT / "csrc/aten/backends/flagos/python_op_caller.h"
CODEGEN = REPO_ROOT / "scripts/codegen/codegen_ops.py"
KERNELS = REPO_ROOT / "csrc/aten/generated/flaggems_python_kernels.cc"


def test_codegen_and_generated_kernels_use_copy_if_different():
    codegen_src = CODEGEN.read_text(encoding="utf-8")
    assert "CopyIfDifferent(" in codegen_src
    # No unconditional {self_name}.copy_(result) in gen_flaggems_python_kernel
    assert "{self_name}.copy_(result)" not in codegen_src

    kernels_src = KERNELS.read_text(encoding="utf-8")
    head, _, _ = kernels_src.partition("// BEGIN GENERATED FLAGGEMS OUT ADAPTERS")
    assert not re.search(r"\bself\.copy_\(result\);", head), (
        "Found unconditional self.copy_(result) in flaggems_python_kernels.cc"
    )
    assert head.count("CopyIfDifferent(self, result);") >= 130


def test_copy_if_different_semantics_cpp(tmp_path):
    """Compile and run CopyIfDifferent against real ATen CPU tensors when C++ compiler is available."""
    torch = pytest.importorskip("torch")
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None or sys.platform == "win32":
        pytest.skip("POSIX C++ compiler unavailable for standalone ATen test")

    # Extract only the inline CopyIfDifferent function from python_op_caller.h
    hdr_text = HEADER.read_text(encoding="utf-8")
    m = re.search(r"(inline void CopyIfDifferent\([\s\S]*?\n\})", hdr_text)
    assert m, "CopyIfDifferent not found in python_op_caller.h"
    func_src = m.group(1)

    cpp = tmp_path / "test_cid.cc"
    exe = tmp_path / "test_cid"
    cpp.write_text(
        "#include <ATen/ATen.h>\n"
        "#include <cassert>\n"
        "#include <iostream>\n"
        + func_src
        + r"""
int main() {
  // 1. Same tensor (is_same): no-op, data intact
  auto a = at::arange(12, at::kFloat).reshape({3, 4});
  CopyIfDifferent(a, a);
  assert(a[0][1].item<float>() == 1.0f);

  // 2. Different handle, identical storage/layout: no-op
  auto a_view = a.view({3, 4});
  assert(!a.is_same(a_view) && a.data_ptr() == a_view.data_ptr());
  CopyIfDifferent(a, a_view);
  assert(a[2][3].item<float>() == 11.0f);

  // 3. Distinct storage: must copy
  auto b = at::full({3, 4}, 7.0f, at::kFloat);
  CopyIfDifferent(a, b);
  assert(at::equal(a, b));

  // 4. Same data_ptr, different strides (transposed view on square matrix):
  //    must NOT short-circuit; delegates to copy_ (which detects partial overlap).
  auto sq = at::arange(16, at::kFloat).reshape({4, 4});
  auto sq_t = sq.transpose(0, 1);
  bool caught_overlap = false;
  try {
    CopyIfDifferent(sq, sq_t);
  } catch (const c10::Error&) {
    caught_overlap = true;
  }
  assert(caught_overlap);

  // 5. Distinct storage with non-contiguous src: must copy accurately.
  auto dst_t = at::zeros({4, 4}, at::kFloat);
  CopyIfDifferent(dst_t, sq_t);
  assert(at::equal(dst_t, sq_t));

  // 6. Empty tensors with matching metadata: safe no-op.
  auto empty_a = at::empty({0, 4}, at::kFloat);
  auto empty_b = at::empty({0, 4}, at::kFloat);
  CopyIfDifferent(empty_a, empty_b);
  assert(empty_a.numel() == 0);

  std::cout << "OK\n";
  return 0;
}
""",
        encoding="utf-8",
    )
    torch_root = Path(torch.__file__).parent
    cmd = [
        compiler,
        "-std=c++17",
        "-O0",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        "-I" + str(torch_root / "include"),
        "-I" + str(torch_root / "include/torch/csrc/api/include"),
        str(cpp),
        "-L" + str(torch_root / "lib"),
        "-Wl,-rpath," + str(torch_root / "lib"),
        "-ltorch_cpu",
        "-lc10",
        "-o",
        str(exe),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0 and run.stdout.strip() == "OK", (run.stdout, run.stderr)
