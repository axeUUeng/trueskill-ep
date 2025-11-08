import math

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import norm

from trueskill_ep.math.gibbs import get_posterior, prediction


def test_prediction_matches_closed_form():
    mu = np.array([30.0, 26.0])
    sigma = np.array([[4.0, 0.5], [0.5, 9.0]])
    beta_var = 5.0

    result = prediction(mu, sigma, beta_var)

    mu_diff = mu[0] - mu[1]
    sigma_diff = beta_var + sigma[0, 0] + sigma[1, 1] - 2 * sigma[0, 1]
    expected = norm.cdf(0.0, loc=mu_diff, scale=math.sqrt(sigma_diff))

    assert math.isclose(result.prob_team2, expected, rel_tol=1e-9)
    assert math.isclose(result.prob_team1, 1 - expected, rel_tol=1e-9)
    assert result.predicted == 1


def test_get_posterior_reproducible():
    kwargs = dict(
        initial_point=[100.0, 102.0],
        num_samples=5,
        outcome=1,
        performance_variance=30.0,
        prior_mean=[100.0, 100.0],
        prior_cov=[[50.0, 0.0], [0.0, 50.0]],
    )

    res_a = get_posterior(rng=np.random.default_rng(123), **kwargs)
    res_b = get_posterior(rng=np.random.default_rng(123), **kwargs)

    assert res_a.samples.shape == (6, 2)
    assert_allclose(res_a.samples[0], [100.0, 102.0])

    expected_cov = np.linalg.inv(
        np.linalg.inv(np.array([[50.0, 0.0], [0.0, 50.0]]))
        + (1.0 / 30.0) * (np.array([[1.0], [-1.0]]) @ np.array([[1.0, -1.0]]))
    )
    assert_allclose(res_a.posterior_cov, expected_cov)

    assert_allclose(res_a.posterior_mean, res_b.posterior_mean)
    assert_allclose(res_a.last_sample, res_b.last_sample)
    assert_allclose(res_a.samples, res_b.samples)
