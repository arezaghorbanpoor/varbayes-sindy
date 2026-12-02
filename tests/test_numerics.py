"""Check feature scaling, coefficient selection, and ODE integration.

Simple feature libraries and analytic solutions provide expected results.
"""
import unittest
import numpy as np
from varbayes_sindy.numerics import scale_feature_columns,summarize_coefficients
from varbayes_sindy.prediction import integrate_coefficient_draws

class IdentityLibrary:
    """Use the state as the sole feature for the scalar test ODE."""
    def transform(self,x): return x

class NumericalTests(unittest.TestCase):
    """Verify unit conversions and integration behavior with controlled data."""

    def test_constant_preserved(self):
        x=np.array([[1.,1.],[1.,2.],[1.,3.]])
        z,s=scale_feature_columns(x)
        np.testing.assert_array_equal(z[:,0],np.ones(3))
    def test_prediction_identity_all_draws(self):
        rng=np.random.default_rng(12)
        x=np.c_[np.ones(20),rng.normal(3,2,(20,4))]
        z,s=scale_feature_columns(x)
        beta=rng.normal(size=(13,2,5))
        np.testing.assert_allclose(z@beta.transpose(0,2,1),
                                   x@(beta/s).transpose(0,2,1),atol=1e-12)
    def test_disabled_normalization(self):
        x=np.array([[2.,3.],[4.,5.]])
        z,s=scale_feature_columns(x,False)
        np.testing.assert_array_equal(x,z)
        np.testing.assert_array_equal(s,np.ones(2))
    def test_threshold_preserves_draws(self):
        samples=np.array([[[.01,1.]],[[.03,2.]]])
        original=samples.copy()
        mean,sparse,support=summarize_coefficients(samples,.1)
        np.testing.assert_allclose(mean,[[.02,1.5]])
        np.testing.assert_allclose(sparse,[[0.,1.5]])
        np.testing.assert_array_equal(support,[[False,True]])
        np.testing.assert_array_equal(samples,original)
    def test_latent_trajectory(self):
        t=np.linspace(0,1,20)
        paths,failures=integrate_coefficient_draws(np.array([[[-1.]]]),IdentityLibrary(),[1.],t)
        self.assertEqual(failures,[])
        np.testing.assert_allclose(paths[0,:,0],np.exp(-t),rtol=1e-6)
    def test_observation_noise_explicit_reproducible(self):
        beta=np.zeros((1000,1,1)); t=np.linspace(0,1,10)
        first,_=integrate_coefficient_draws(beta,IdentityLibrary(),[0.],t,.2,12)
        second,_=integrate_coefficient_draws(beta,IdentityLibrary(),[0.],t,.2,12)
        np.testing.assert_array_equal(first,second)
        self.assertAlmostEqual(float(first.std()),.2,delta=.01)
    def test_failure_not_silently_dropped(self):
        class BadLibrary:
            def transform(self,x): raise ValueError("deliberate failure")
        with self.assertRaises(RuntimeError):
            integrate_coefficient_draws(np.zeros((2,1,1)),BadLibrary(),[1.],[0.,1.])
        paths,failures=integrate_coefficient_draws(np.zeros((2,1,1)),BadLibrary(),[1.],[0.,1.],allow_failed=True)
        self.assertEqual(len(failures),2)
        self.assertTrue(np.isnan(paths).all())
    def test_time_validation(self):
        with self.assertRaises(ValueError):
            integrate_coefficient_draws(np.zeros((1,1,1)),IdentityLibrary(),[0.],[1.,0.])

if __name__=="__main__":
    unittest.main()
