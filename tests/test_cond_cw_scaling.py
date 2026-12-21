import unittest
from unittest.mock import patch

import numpy as np

from experiments.precision_study import cond_cw_scaling as scaling


class ConditionalCurieWeissTest(unittest.TestCase):
    def test_complex_parity_phase_in_both_evaluators(self):
        # The phase aligns |00> and -i|11>, giving pair parity +1 on either draw.
        # At beta = log(3) the two-spin target has pair parity 1/2.
        betas = np.array([np.log(3.0)])
        theta = np.array([-np.pi / 4])
        generators = np.array([[1, 0]], dtype=np.float32)
        masks = [np.ones((1, 2), dtype=np.float32)]

        with (
            patch.object(scaling, "schedule_s1", return_value=np.array([np.pi / 2])),
            patch.object(scaling, "DENSE_BETAS", betas),
        ):
            loss = scaling.eval_truth_mmd(theta, generators, betas, 2, masks, eval_S=4)
            magnetization, _ = scaling.eval_m2_dense(
                theta, generators, 2, banks=1, n_pairs=1, n_samples=4
            )

        np.testing.assert_allclose(loss, [0.25], atol=1e-6)
        np.testing.assert_allclose(magnetization, [1.0], atol=1e-6)
