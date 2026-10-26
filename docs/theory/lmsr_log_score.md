# LMSR cost function and the sequential logarithmic scoring rule

Hanson's logarithmic market scoring rule (LMSR, Hanson 2003) prices a market on $k$ mutually
exclusive outcomes, such as the buckets of a daily-maximum-temperature market, from a single
convex cost function. This note shows that trading against it is exactly a sequence of
logarithmic scoring-rule payments, and `weather_pm_quant.evaluation.lmsr` reproduces the identity
numerically (`tests/test_evaluation.py::TestLmsr`).

## Definitions

With liquidity parameter $b > 0$ and outstanding share vector $q \in \mathbb{R}^k$:

$$C(q) = b \ln \sum_{i=1}^{k} e^{q_i / b}, \qquad p_i(q) = \frac{\partial C}{\partial q_i} = \frac{e^{q_i/b}}{\sum_j e^{q_j/b}} .$$

Prices are positive and sum to one, so they are a probability vector. A trader who moves the
market from $q$ to $q' = q + \Delta q$ pays $C(q') - C(q)$ and receives $\Delta q_j$ if outcome $j$
occurs.

## The identity

From the definition of the price, $q_j / b = \ln p_j + C(q)/b$ for every $j$. Therefore

$$q'_j - q_j = b\,(\ln p'_j - \ln p_j) + C(q') - C(q).$$

The trader's net payoff if outcome $j$ occurs is

$$\Delta q_j - \bigl(C(q') - C(q)\bigr) = b\,\bigl(\ln p'_j - \ln p_j\bigr).$$

This is $b$ times the difference between the logarithmic score $\ln p_j$ of the new price vector
and that of the old one. The cost function is therefore a sequential logarithmic scoring rule: each
trader is paid for the improvement of the public probability vector, measured by the log score of
the realised outcome.

## Consequences

**Telescoping.** Over a sequence of trades the payoffs add up to
$b\,(\ln p_{T,j} - \ln p_{0,j})$. The market maker's total loss equals the traders' total gain.
Starting from uniform prices, $p_{0,j} = 1/k$, so the loss is
$b\,\ln(k\, p_{T,j}) \le b \ln k$: the worst case is bounded by $b \ln k$ whatever the traders do.

**Propriety.** A trader with belief $r$ expects a payoff
$b \sum_j r_j (\ln p'_j - \ln p_j)$ from moving the prices to $p'$. By Gibbs' inequality this is
maximised at $p' = r$, so the best response is to move the market to one's true belief. This is
the property that makes the logarithmic score a proper scoring rule.

**Link to evaluation.** The same log score is `weather_pm_quant.evaluation.log_score` (binary
events) and `log_score_categorical` (bucket distributions), with the sign flipped to a loss.

## Simulation

`simulate_lmsr(b, n_outcomes, n_trades, seed)` starts from $q = 0$, applies random trades,
draws an outcome, and records for each trade both the cost-function payoff
$\Delta q_j - \Delta C$ and the score difference $b(\ln p'_j - \ln p_j)$. The tests assert that
the two agree to $10^{-9}$ for every trade, that the maker's loss equals both the sum of the
payoffs and $b \ln(k\,p_{T,j})$, that it never exceeds $b \ln k$, that the prices are the numerical
gradient of $C$, and that trading to a belief $r$ earns more in expectation than moving to any of
200 random price vectors.

## Reference

Hanson, R. (2003). Combinatorial information market design. *Information Systems Frontiers* 5(1),
107-119.
