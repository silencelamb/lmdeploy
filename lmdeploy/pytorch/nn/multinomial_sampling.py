# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..backends import get_backend
from ..backends.multinomial_sampling import MultinomialSamplingBuildSpec
from ..devices import get_device_manager


class _MultinomialSampling:
    """Resolve the active backend only on first use of a device type."""

    def __init__(self):
        self.forward = get_backend().build_op(MultinomialSamplingBuildSpec()).forward


_MULTINOMIAL_SAMPLING_IMPL_CACHE: dict[str, _MultinomialSampling] = {}


def multinomial_sampling(scores: torch.Tensor,
                         seeds: torch.LongTensor,
                         offsets: torch.LongTensor,
                         indices: torch.Tensor = None):
    """Multinomial sampling op."""
    device_type = get_device_manager().current_context().device_type
    impl = _MULTINOMIAL_SAMPLING_IMPL_CACHE.get(device_type)
    if impl is None:
        impl = _MultinomialSampling()
        _MULTINOMIAL_SAMPLING_IMPL_CACHE[device_type] = impl
    return impl.forward(scores, seeds, offsets, indices)
