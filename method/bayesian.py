"""Deprecated compatibility shim.

The active reproduction uses the vendored official paper code in
`method/official_repo/` plus `method/run_official_captain.py`.
This module only preserves older imports and is not part of the active method.
"""

from eval.bayesian import (
    ParticleFilter,
    build_particle_filter_from_revealed,
    question_templates_to_functions,
    MAX_EIG,
    DEFAULT_EPSILON,
    binary_entropy,
)
