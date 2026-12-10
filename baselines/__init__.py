"""Baseline registry. Every entry is fn(batch) -> xyz_pred [B,Q,3] (see docs/INTERFACE.md)."""

from baselines.simple import (DEFAULT_DEPTH, fit_depth_prior, linear_oracle, make_const_depth,  # noqa: F401
                              static_oracle)


def get_baselines(depth_prior=DEFAULT_DEPTH, include_classical=True):
    """depth_prior: median scene depth, ideally from fit_depth_prior(train_loader)."""
    methods = {
        "const_depth": make_const_depth(depth_prior),
        "static_oracle": static_oracle,
        "linear_oracle": linear_oracle,
    }
    if include_classical:
        from baselines.classical import make_triangulation  # needs opencv
        methods["triangulation"] = make_triangulation(depth_prior)
    return methods


ORACLES = {"static_oracle", "linear_oracle"}
