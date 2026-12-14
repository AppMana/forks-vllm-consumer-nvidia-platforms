# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPUModelRunner must never silently skip KV-block zeroing.

The scheduler emits `new_block_ids_to_zero` only when
`kv_cache_config.needs_kv_cache_zeroing` is set, and DSV4 sets it: the fp32
compressor state shares the cache with the fp8_ds_mla KV, so a freshly
allocated block that is not zeroed decodes stale bytes to NaN.
"""

import ast
import inspect
import textwrap


def _v2_new_block_ids_branch() -> ast.If:
    """The `if scheduler_output.new_block_ids_to_zero:` body in update_requests."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    tree = ast.parse(textwrap.dedent(inspect.getsource(GPUModelRunner.update_requests)))
    branches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and "new_block_ids_to_zero" in ast.unparse(node.test)
    ]
    assert len(branches) == 1, (
        f"expected one new_block_ids_to_zero branch, found {len(branches)}"
    )
    return branches[0]


def test_v2_runner_builds_the_zeroer_on_demand() -> None:
    """The v2 branch must recover, not assert and not skip.

    Would have caught 3ff0b7bc2a: the branch opened with
    `assert self.kv_block_zeroer is not None` and died on the first request
    of every DSV4 serve.
    """
    body = ast.unparse(_v2_new_block_ids_branch())

    assert "_init_kv_zero_meta" in body, (
        "the v2 runner does not build the KV block zeroer when it is missing"
    )
    assert "zero_block_ids" in body
    assert "assert self.kv_block_zeroer is not None" not in body, (
        "the v2 runner asserts on the zeroer instead of building it; that "
        "kills the worker on the first request"
    )


def test_worker_eager_init_covers_both_runners() -> None:
    """`gpu_worker` builds the zeroer only if the runner exposes the hook."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    assert hasattr(GPUModelRunner, "_init_kv_zero_meta"), GPUModelRunner.__name__
