# Bayesian Experimental Design implementation
# Re-exports from eval/ for backward compatibility
from eval.bayesian import (
    ParticleFilter,
    build_particle_filter_from_revealed,
    question_templates_to_functions,
    MAX_EIG,
    DEFAULT_EPSILON,
    binary_entropy,
)
