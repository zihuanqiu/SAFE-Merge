import sys
from fusion_bench.utils.lazy_imports import LazyImporter

_exports = {'base_algorithm': ['BaseModelFusionAlgorithm', 'BaseAlgorithm'], 'dummy': ['DummyAlgorithm']}
sys.modules[__name__] = LazyImporter(__name__, __file__, _exports)
