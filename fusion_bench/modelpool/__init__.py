import sys
from fusion_bench.utils.lazy_imports import LazyImporter

_exports = {'base_pool': ['BaseModelPool'], 'clip_vision': ['CLIPVisionModelPool']}
sys.modules[__name__] = LazyImporter(__name__, __file__, _exports)
