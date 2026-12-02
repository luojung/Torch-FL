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

"""FlagOS and CPU tensor-transfer contracts for multiprocessing."""

from multiprocessing.reduction import ForkingPickler

import pytest

import torch_fl  # noqa: F401  # Load the vendor runtime before importing torch.
import torch
import torch.multiprocessing as mp

_FLAGOS_ERROR = "torch.multiprocessing cannot share FlagOS storage"


def _increment(tensor):
    tensor.add_(1)


@pytest.mark.anyplatform
@pytest.mark.parametrize("size", [0, 2])
def test_spawn_rejects_flagos_tensor(size):
    tensor = torch.tensor([1.0] * size, device="flagos:0")
    process = mp.get_context("spawn").Process(target=_increment, args=(tensor,))
    try:
        with pytest.raises(RuntimeError, match=_FLAGOS_ERROR):
            process.start()
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=30)
        process.close()


@pytest.mark.anyplatform
def test_forking_pickler_rejects_flagos_storage():
    tensor = torch.tensor([1.0, 2.0], device="flagos:0")
    with pytest.raises(RuntimeError, match=_FLAGOS_ERROR):
        ForkingPickler.dumps(tensor.untyped_storage())


@pytest.mark.anyplatform
def test_spawn_preserves_cpu_tensor_sharing():
    tensor = torch.tensor([1.0, 2.0], device="cpu")
    process = mp.get_context("spawn").Process(target=_increment, args=(tensor,))
    process.start()
    try:
        process.join(timeout=60)
        assert process.exitcode == 0
        torch.testing.assert_close(tensor, torch.tensor([2.0, 3.0], device="cpu"))
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=30)
        process.close()
