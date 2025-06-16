"""Industrial machine learning recommendation toolkit."""

# Expose module names for external convenience without importing heavy
# dependencies at import time. Actual classes reside in
# :mod:`industrial_ml.model_interface`.

__all__ = [
    'NSGARecommender',
    'RLRecommender',
    'HybridRecommender',
    'CoopHybridRecommender',
    'BPRRecommender',
    'MOEADRecommender',
    'GBEARecommender',
    'RNSGAIIIRecommender',
]
