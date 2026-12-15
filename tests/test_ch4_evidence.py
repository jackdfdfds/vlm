import unittest

import numpy as np

from experiments.ch4.evidence_curve import metrics


class FixedTrack(unittest.TestCase):
    def test_causal_block(self):
        trace = np.zeros((42,4,2,8,2))
        trace[0,:,:, :,0]=.8
        trace[1:,:,:, :,1]=.5
        report = metrics(trace,1)
        np.testing.assert_allclose(report["mass"][1:],.5)
        for key in ("coverage","recall"):
            np.testing.assert_allclose(report["T_"+key][1:],0)
            np.testing.assert_allclose(report["E_"+key],1)
            np.testing.assert_allclose(report["P20_"+key][1:20],0)
            np.testing.assert_allclose(report["P20_"+key][20:],1)
