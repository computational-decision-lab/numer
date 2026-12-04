# Benchmark-Residual Blend Diagnostic Design

## Intent

Test whether a small, fixed blend of the existing raw-label Jupiter-60 model and its public-benchmark-residual counterpart improves the sampled-support neutralized benchmark contribution proxy.

## Goals

- Preserve the completed benchmark-residual experiment as the immutable parent.
- Compare identical prediction support, target maturity, neutralizers, and benchmark values.
- Predeclare a primary 75% raw-label / 25% residual blend.
- Report raw CORR/BMC, neutral correlation, neutralized public-benchmark contribution proxy, paired 13-era block bootstrap, fold and year deltas, and prediction correlation.
- Keep the result as consumed-development research evidence only.

## Non-goals

- No refit, hyperparameter search, production promotion, upload, submission, or staking.
- No claim of official NCORR or NMMC. The public benchmark is only an offline comparator.
- No selection of a weight from the observed score. The auxiliary weights are fixed diagnostics.

## Formula

For each era, transform each component prediction independently with tie-kept cross-sectional rank followed by the Numerai Gaussian transform. For satellite weight `w`, construct

`blend_w = (1 - w) * gaussian(rank(raw)) + w * gaussian(rank(residual))`.

The final blend is passed to the existing per-era neutralized scoring implementation, which applies its canonical rank/Gaussian step before neutralization. The primary contrast is `w=0.25` minus the raw-label arm.

## Fixed grid

The registered grid is `w in {0.00, 0.10, 0.20, 0.25, 0.30}`. Weight 0.25 is the only primary hypothesis. The remaining values are secondary diagnostics and are not a model-selection procedure.

## Evidence boundary

All rows are from the consumed 2019-2023 development period and cover 261 eras with 2,048 securities per era. Results cannot establish fresh out-of-sample skill, official NMMC, Top 1% rank, or production readiness.

## Safety

The runner is read-only with respect to Numerai. It creates local immutable artifacts and explicitly records that no upload, submission, stake, or production promotion occurred.
