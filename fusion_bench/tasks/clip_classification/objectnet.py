from fusion_bench.dataset.objectnet import get_objectnet_classnames
from fusion_bench.tasks.clip_classification.imagenet import imagenet_templates

classnames = get_objectnet_classnames(use_imagenet_classnames=False)
templates = [lambda c, prompt=prompt: prompt.format(c) for prompt in imagenet_templates]
