import sys
from fusion_bench.utils.lazy_imports import LazyImporter

_exports = {'base_pool': ['BaseTaskPool'], 'clip_vision': ['CLIPVisionModelTaskPool'], 'dummy': ['DummyTaskPool']}
sys.modules[__name__] = LazyImporter(__name__, __file__, _exports)
