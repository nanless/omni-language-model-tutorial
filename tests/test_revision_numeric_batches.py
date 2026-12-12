"""Independent small cases for the CPU exercise shortcuts."""
from itertools import product
import unittest

import numpy as np

from codes.chapters.ch09.core.data_pretraining import _packed_attention_leakage
from codes.chapters.ch15.core.beamforming_oa import _viterbi_decode


class NumericBatchTests(unittest.TestCase):
    def test_nonzero_cross_document_mass(self):
        ids = np.array([0, 0, 1, 1])
        causal = np.tri(4, dtype=bool)
        blocks = causal & (ids[:, None] == ids[None, :])
        self.assertEqual(_packed_attention_leakage(blocks, ids), 0.0)
        # Drop isolation. The last two queries leak two of three, then two of four.
        self.assertAlmostEqual(_packed_attention_leakage(causal, ids), 2 / 3 + 2 / 4)
        blocks[2] = False
        with self.assertRaisesRegex(ValueError, "visible key"):
            _packed_attention_leakage(blocks, ids)

    def test_independent_viterbi_paths_by_enumeration(self):
        trans = np.log([[0.8, 0.2], [0.3, 0.7]])
        init = np.log([0.6, 0.4])
        obs = np.log([[[0.1, 0.9], [0.9, 0.1], [0.8, 0.2]],
                      [[0.8, 0.2], [0.1, 0.9], [0.1, 0.9]]])
        expected = []
        for utterance in obs:
            def score(path):
                a, b, c = path
                return (init[a] + utterance[0, a] + trans[a, b] + utterance[1, b]
                        + trans[b, c] + utterance[2, c])
            best = max(product(range(2), repeat=3), key=score)
            expected.append(best)
            np.testing.assert_array_equal(_viterbi_decode(utterance, trans, init), best)
        np.testing.assert_array_equal(_viterbi_decode(obs, trans, init), expected)
        np.testing.assert_array_equal(_viterbi_decode(obs[:, :1], trans, init), [[1], [0]])
