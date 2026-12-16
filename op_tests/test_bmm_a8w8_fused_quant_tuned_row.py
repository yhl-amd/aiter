# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The fused-quant batched entry asks the preshuffle table for the bf16 entry's row.

``_fused_quant_tuned_kernel`` looks the shape up in the same preshuffle table
as ``batched_gemm_a8w8_mxscale_bpreshuffle``, with the caller's shape, arch and
CU count. On gfx950 a flydsl row's kernelName goes to the runner as is; no row
or an opus row leaves the choice to the runner (None). Which gfx1250 rows the
fused epilogue serves is covered by test_bmm_a8w8_fused_quant_supported.py.
CPU only: the table lookup is patched, nothing launches.
"""

import unittest
from unittest.mock import patch

_LOOKUP = "aiter.ops.batched_gemm_op_a8w8.lookup_mxscale_bmm_config"
# A CU count other than _SHAPE_950's, so the lookup must get the caller's.
_SHAPE = (8, 48, 1024, 4096, "32x32", "gfx1250", 80)
_SHAPE_950 = (8, 48, 1024, 4096, "32x32", "gfx950", 256)
# The gfx950 row for exactly _SHAPE_950 in the DSv4 batched preshuffle table.
_FLYDSL_NAME_950 = "flydsl_bmm_mxfp8_mfma_t64x32x512_w2x2_nb3_sk1_nt"


class TestFusedQuantTunedRow(unittest.TestCase):
    def _pick(self, row, shape):
        from aiter.ops import batched_gemm_op_a8w8 as op

        op._fused_quant_tuned_kernel.cache_clear()
        try:
            with patch(_LOOKUP, return_value=row) as lookup:
                name = op._fused_quant_tuned_kernel(*shape)
        finally:
            op._fused_quant_tuned_kernel.cache_clear()
        lookup.assert_called_once()
        args, kwargs = lookup.call_args
        self.assertEqual(args, shape[:4])
        self.assertEqual(kwargs["w_scale_block"], shape[4])
        self.assertTrue(kwargs["bpreshuffle"])
        self.assertEqual((kwargs["gfx"], kwargs["cu_num"]), shape[5:])
        return name

    def test_lookup_gets_the_callers_shape_arch_and_cu_count(self):
        for shape in (_SHAPE, _SHAPE_950):
            with self.subTest(gfx=shape[5]):
                self.assertIsNone(self._pick(None, shape))

    def test_gfx950_flydsl_row_name_is_passed_through(self):
        row = {"libtype": "flydsl", "kernelName": _FLYDSL_NAME_950}
        self.assertEqual(self._pick(row, _SHAPE_950), _FLYDSL_NAME_950)

    def test_gfx950_opus_row_keeps_the_runner_choice(self):
        row = {"libtype": "opus", "kernelName": "opus_bmm_a8w8_mxscale_tile"}
        self.assertIsNone(self._pick(row, _SHAPE_950))


if __name__ == "__main__":
    unittest.main()
