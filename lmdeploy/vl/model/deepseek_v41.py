# Copyright (c) OpenMMLab. All rights reserved.
"""Multimodal frontend for DeepSeek-V4.1."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from lmdeploy.deepseek_v41_encoding import IMAGE_PLACEHOLDER, _Prompt, tokenize_prompt
from lmdeploy.pytorch.models.deepseek_v41.image_processor import V41ImageProcessor, _unwrap_hf_tokenizer
from lmdeploy.pytorch.multimodal.data_type import make_multimodal_content_hash
from lmdeploy.tokenizer import Tokenizer
from lmdeploy.vl.constants import Modality
from lmdeploy.vl.model.base import VISION_MODELS, MultimodalSpecialTokens, VisionModel


@VISION_MODELS.register_module()
class DeepSeekV41VisionModel(VisionModel):
    """Prepare DeepSeek-V4.1 images for the native PyTorch vision tower."""

    _arch = ['DeepseekV41ForCausalLM']

    @classmethod
    def match(cls, config):
        arch = config.architectures[0] if getattr(config, 'architectures', None) else None
        if arch not in cls._arch:
            return False
        vcfg = getattr(config, 'vision_config', None)
        if vcfg is None:
            return False
        n_layers = (
            vcfg.get('num_hidden_layers', 32)
            if isinstance(vcfg, Mapping)
            else getattr(vcfg, 'num_hidden_layers', 32)
        )
        return int(n_layers) > 0

    def build_preprocessor(self, trust_remote_code: bool = False):
        if self.backend not in ('', None, 'pytorch'):
            raise ValueError('DeepSeek-V4.1 image preprocessing currently supports only the PyTorch engine.')

        self.image_processor = V41ImageProcessor.from_config(self.hf_config, dtype=torch.bfloat16)
        self.tokenizer = Tokenizer(self.model_path, trust_remote_code=trust_remote_code)
        self.image_token = IMAGE_PLACEHOLDER
        self.image_token_id = int(self.image_processor.image_token_id)

        hf_tok = _unwrap_hf_tokenizer(self.tokenizer)
        if hasattr(hf_tok, 'convert_tokens_to_ids'):
            token_id = hf_tok.convert_tokens_to_ids(self.image_token)
            unk_id = getattr(hf_tok, 'unk_token_id', None)
            if token_id is not None and token_id != unk_id and int(token_id) != self.image_token_id:
                raise ValueError(
                    f'DeepSeek-V4.1 image placeholder token mismatch: '
                    f'tokenizer={token_id}, config={self.image_token_id}.'
                )

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=self.image_token,
            image_token_id=self.image_token_id,
        )

    def _encode_prompt(self, input_prompt: str | list[int]) -> list[int]:
        if isinstance(input_prompt, str):
            hf_tok = _unwrap_hf_tokenizer(self.tokenizer)
            if isinstance(input_prompt, _Prompt):
                return tokenize_prompt(input_prompt, hf_tok)
            if hasattr(self.tokenizer, 'model'):
                return list(self.tokenizer.encode(input_prompt, add_bos=True))
            return list(hf_tok.encode(input_prompt))
        return [int(tok) for tok in input_prompt]

    def preprocess(
        self,
        messages: list[dict],
        input_prompt: str | list[int],
        mm_processor_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del mm_processor_kwargs
        mm_items = self.collect_multimodal_items(messages)
        raw_images: list[Any] = []
        for modality, data, _ in mm_items:
            if modality not in (Modality.IMAGE, Modality.IMAGE.value):
                raise ValueError(f'DeepSeek-V4.1 only supports image inputs, got modality {modality!r}.')
            raw_images.append(data)

        prompt_tokens = self._encode_prompt(input_prompt)
        target_dtype = (
            self.mm_feature_dtype
            if isinstance(self.mm_feature_dtype, torch.dtype) and self.mm_feature_dtype.is_floating_point
            else torch.bfloat16
        )
        processed = self.image_processor.process_images(raw_images, dtype=target_dtype) if raw_images else []
        input_ids, _, offsets, _ = self.image_processor.build_token_layout(prompt_tokens, processed)

        multimodal: list[dict[str, Any]] = []
        for item, offset in zip(processed, offsets):
            meta = dict(
                image_grid_thw=item.image_grid_thw,
                token_types=item.token_types,
                image_token_id=self.image_token_id,
            )
            multimodal.append(
                dict(
                    modality=Modality.IMAGE,
                    pixel_values=item.pixel_values,
                    image_grid_thw=item.image_grid_thw,
                    token_types=item.token_types,
                    content_hash=make_multimodal_content_hash(item.pixel_values, meta),
                    offset=offset,
                    image_token_id=self.image_token_id,
                    image_tokens=item.num_tokens,
                )
            )
        return dict(input_ids=input_ids, multimodal=multimodal)
