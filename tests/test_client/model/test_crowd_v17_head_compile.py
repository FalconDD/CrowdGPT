"""Compiled Crowd-v1.7 head wrapper: opt-out, eager fallback and CUDA-bf16 gating."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:  # pragma: no cover - depends on the environment, not on the code
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import client  # noqa: E402

v17 = client.crowd_v17


class CompiledHeadWrapperTest(unittest.TestCase):
    def setUp(self):
        self._saved = (v17._COMPILED_HEAD_LOSS, v17._HEAD_COMPILE_FAILED)

    def tearDown(self):
        v17._COMPILED_HEAD_LOSS, v17._HEAD_COMPILE_FAILED = self._saved

    def test_env_zero_disables_head_compile(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_HEAD_COMPILE": "0"}):
            self.assertFalse(v17._head_compile_enabled())

    def test_warm_skips_fp32_and_non_cuda_without_compiling(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_HEAD_COMPILE": "1"}):
            self.assertFalse(v17._warm_compiled_head(object(), 2, 4096, (False, None)))
            cpu_model = SimpleNamespace(main_device=torch.device("cpu"), head_on_gpu=True)
            self.assertFalse(v17._warm_compiled_head(cpu_model, 2, 4096, (True, torch.bfloat16)))

    def test_compiled_failure_falls_back_to_eager_once(self):
        seen = []
        def eager(*args, **kwargs):
            seen.append((args, kwargs))
            return "eager"
        def broken(*args, **kwargs):
            raise RuntimeError("compile failed")
        with mock.patch.object(v17, "_v17_fused_head_loss", eager):
            v17._COMPILED_HEAD_LOSS = broken
            v17._HEAD_COMPILE_FAILED = False
            self.assertEqual(v17._compiled_fused_head_loss(1, 2, three=3), "eager")
            self.assertTrue(v17._HEAD_COMPILE_FAILED)
            self.assertIsNone(v17._COMPILED_HEAD_LOSS)
            self.assertEqual(seen, [((1, 2), {"three": 3})])
            # after the one fallback the wrapper keeps using eager without retrying the broken fn
            self.assertEqual(v17._compiled_fused_head_loss(4), "eager")
            self.assertEqual(len(seen), 2)


if __name__ == "__main__":
    unittest.main()
