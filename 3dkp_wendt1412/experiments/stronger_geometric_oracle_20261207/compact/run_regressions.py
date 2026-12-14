import test_exact_changes
import unittest
import test_decomposed_regression,test_integrated_regression
suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in (test_exact_changes,test_decomposed_regression,test_integrated_regression))
r=unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not r.wasSuccessful())
