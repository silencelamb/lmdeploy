# Copyright (c) OpenMMLab. All rights reserved.
from typing import Literal

from lmdeploy.pytorch import envs


def get_cuda_communication_policy(dist_config, group_name: Literal['tp', 'dcp'] = 'tp'):
    """Resolve opt-ins shared by Ray device binding and communicator admission.

    Return FlashInfer reduction, explicit symmetric reduction and symmetric gather flags, or None for an unsupported
    distribution. Provider conflicts are checked collectively by the communicator before allocating any workspace.
    """
    if getattr(dist_config, 'enable_deterministic', False):
        return None
    replicated_tp_ep = (
        dist_config.ep > 1
        and dist_config.attn_tp == dist_config.ep
        and getattr(dist_config, 'moe_tp', None) == 1
    )
    if dist_config.dp != 1 or (dist_config.ep != 1 and not replicated_tp_ep) or dist_config.enable_microbatch:
        return None
    is_tp = group_name == 'tp'
    enable_gather = (
        (is_tp and envs.enable_symm_mem_lmhead)
        if replicated_tp_ep
        else (dist_config.communication_backend == 'auto' or (is_tp and envs.enable_symm_mem_lmhead))
    )
    return (is_tp and envs.enable_flashinfer_allreduce,
            is_tp and envs.enable_symm_mem_allreduce,
            enable_gather)


def requires_cuda_peer_visibility(dist_config, moe_backend: str) -> bool:
    """Whether workers need to see peer GPUs for node-local communication."""
    if moe_backend == 'deepgemm_mega_moe':
        return True
    for group_name, size in (('tp', dist_config.attn_tp), ('dcp', dist_config.dcp)):
        policy = get_cuda_communication_policy(dist_config, group_name)
        if size > 1 and policy is not None and any(policy):
            return True
    return False
