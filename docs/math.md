# Mathematical derivations

This document collects the key equations and derivations used in the
TrueSkill‑EP implementation. Reading the original TrueSkill paper
[*Herbrich et al., 2006*](https://www.microsoft.com/en-us/research/project/trueskill-ranking-system/) is highly recommended for
a complete exposition. Here we summarise the main components of the
factor graph and the expectation propagation (EP) updates.

## Model structure

We model each player's latent skill \(s_i\) as a Gaussian random
variable with prior \(s_i \sim \mathcal N(\mu_0, \sigma_0^2)\). When a
player competes, they exhibit a *performance* \(p_i\) drawn from
\(\mathcal N(s_i, \beta^2)\). Team performance is the sum of
individual performances. The difference between the performances of two
teams in a match is

\[d = \sum_{i \in A} p_i \;\; - \;\; \sum_{j \in B} p_j.\]

The match outcome depends on this difference relative to a draw
margin \(m\): if \(d > m\) team \(A\) wins; if \(|d| \le m\) the result
is a draw; otherwise team \(B\) wins. The margin \(m\) is chosen so
that \(P(|d| \le m)\) equals a target draw probability.

The resulting graphical model is a chain of linear Gaussian factors
terminated by a non‑linear truncation at the outcome. EP allows us to
approximate the non‑linear node by a Gaussian message.

## Canonical Gaussian parameters

A univariate Gaussian with mean \(\mu\) and variance \(\sigma^2\) can be
written in *canonical form* with parameters

\[\tau = \frac{1}{\sigma^2}, \quad \eta = \frac{\mu}{\sigma^2}.\]

Multiplication of two independent Gaussians corresponds to adding
canonical parameters, and division corresponds to subtracting them.

## Truncation updates

When the outcome node truncates the performance difference \(d\), the
posterior over \(d\) is a truncated Gaussian. The EP update requires
computing the first two moments (mean and variance) of this truncated
Gaussian. Following the notation of [Moser et al., 2007], define

\[V(z) = \frac{\phi(z)}{\Phi(z)},\quad W(z) = V(z) \bigl[ V(z) + z \bigr],\]

where \(\phi\) and \(\Phi\) are the standard normal PDF and CDF,
respectively. For a one‑sided truncation at a threshold \(m\), let
\(z = (\mu - m)/\sigma\). The updated mean and variance of the
performance difference are

\[\mu' = \mu + \sigma V(z),\quad \sigma'^2 = \sigma^2 \bigl[1 - W(z)\bigr].\]

For a loss, the update uses \(-z\), and for a draw one must combine
two one‑sided truncations. See the source code in
`trueskill_ep/core/factors.py` for details.

## References

- Herbrich, R., Minka, T., & Graepel, T. (2006). **TrueSkill™: A
  Bayesian Skill Rating System**. In *Advances in Neural Information
  Processing Systems* (NIPS) 19, 569–576. [PDF](https://www.microsoft.com/en-us/research/uploads/prod/2006/01/NIPS2006_269-277.pdf)
- Moser, A., Herbrich, R., Graepel, T., & Stern, D. (2007). **TrueSkill
  through Time: An Extension of the TrueSkill Rating System to
  Accommodate Time Dynamics**. In *Advances in Neural Information
  Processing Systems* (NIPS) 20.