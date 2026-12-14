"""Statistical sanity checks with known null and exact sign-flip probabilities."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('paired',Path(__file__).resolve().parents[1]/'src/semantic/compare_semantic_study.py')
paired=importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)

class PairedTests(unittest.TestCase):
    def test_holm_correction_preserves_input_order(self):
        rows = [{"p_two_sided": value} for value in (0.04, 0.01, 0.03)]
        paired.holm(rows, key="adjusted")
        self.assertEqual([r["adjusted"] for r in rows], [0.06, 0.03, 0.06])

    def test_equal_systems(self):
        result=paired.paired_test(np.zeros(20),permutations=1000,bootstraps=1000)
        self.assertEqual(result['p_two_sided'],1)
        self.assertEqual(result['bootstrap_95_percent_ci'],[0,0])
        self.assertEqual(result['queries_tied'],20)

    def test_known_exact_sign_flip_probability(self):
        # Eight +1 differences: only all-positive/all-negative signs reach |mean|=1.
        result=paired.paired_test(np.ones(8),permutations=100000,bootstraps=1000)
        self.assertLess(abs(result['p_two_sided']-2/256),0.001)
        self.assertEqual(result['bootstrap_95_percent_ci'],[1,1])

if __name__=='__main__':unittest.main()
