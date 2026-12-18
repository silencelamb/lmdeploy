# Copyright (c) OpenMMLab. All rights reserved.
from .reasoning_parser import ReasoningParser, ReasoningParserManager


@ReasoningParserManager.register_module('deepseek-v41')
class DeepSeekV41ReasoningParser(ReasoningParser):
    """Reasoning parser for DeepSeek-V4.1 thinking mode."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.thinking_mode = kwargs.get('thinking_mode', None)
        self.thinking = kwargs.get('thinking', None)
        self.enable_thinking = kwargs.get('enable_thinking', None)

    def starts_in_reasoning_mode(self) -> bool:
        if self.thinking_mode is not None:
            return self.thinking_mode == 'thinking'
        return self.thinking is True or self.enable_thinking is True
