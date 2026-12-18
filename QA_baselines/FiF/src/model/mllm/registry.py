

from typing import Dict, Type, Union

from src.model.mllm.base_mllm import BaseMLLM

from src.model.mllm.mllms.chatgpt5._base import ChatGPT5, ChatGPT5_Factory
from src.model.mllm.mllms.chatgpt5_mini._base import ChatGPT5_Mini, ChatGPT5_Mini_Factory
from src.model.mllm.mllms.chatgpt5_nano._base import ChatGPT5_Nano, ChatGPT5_Nano_Factory
from src.model.mllm.mllms.qwen2_5_7b._base import Qwen2_5_7B, Qwen2_5_7B_Factory
from src.model.mllm.mllms.qwen2_5_vl_7b._base import Qwen2_5_VL_7B, Qwen2_5_VL_7B_Factory
from src.model.mllm.mllms.llama3_1_8b._base import Llama3_1_8B, Llama3_1_8B_Factory
from src.model.mllm.mllms.gemini_25_pro._base import Gemini25Pro, Gemini25Pro_Factory
from src.model.mllm.mllms.gemini_31_pro._base import Gemini31Pro, Gemini31Pro_Factory
from src.model.mllm.mllms.gemini_3_flash._base import Gemini3Flash, Gemini3Flash_Factory
from src.model.mllm.mllms.glm_4_6v._base import GLM4_6V, GLM4_6V_Factory
from src.model.mllm.mllms.glm_4_6v_openrouter._base import GLM4_6V_OpenRouter, GLM4_6V_OpenRouter_Factory
from src.model.mllm.mllms.qwen3_5_27b._base import Qwen3_5_27B, Qwen3_5_27B_Factory
from src.model.mllm.mllms.qwen3_5_27b_fp8._base import Qwen3_5_27B_FP8, Qwen3_5_27B_FP8_Factory
from src.model.mllm.mllms.qwen3_5_397b._base import Qwen3_5_397B, Qwen3_5_397B_Factory
from src.model.mllm.mllms.llama3_2_11b_vision._base import Llama3_2_11B_Vision, Llama3_2_11B_Vision_Factory
from src.model.mllm.mllms.claude_sonnet._base import ClaudeSonnet, ClaudeSonnet_Factory
from src.model.mllm.mllms.claude_haiku._base import ClaudeHaiku, ClaudeHaiku_Factory
from src.model.mllm.mllms.gpt4o_mini._base import GPT4oMini, GPT4oMini_Factory
from src.model.mllm.mllms.kimi_k2_5._base import KimiK2_5, KimiK2_5_Factory
from src.model.mllm.mllms.gpt6_luna_uva._base import GPT6LunaUvA, GPT6LunaUvA_Factory
from src.model.mllm.mllms.qwen_uva._base import (
    Qwen3_6UvA_Factory, Qwen3_5UvA_Factory, Qwen3_5_9B_Ollama_Factory,
    MistralLarge4UvA_Factory, MistralSmall32UvA_Factory, Qwen25VLUvA_Factory,
)


MLLM_REGISTRY: Dict[str, Type[BaseMLLM]] = {
    "chatgpt5": ChatGPT5_Factory,
    "chatgpt5_mini": ChatGPT5_Mini_Factory,
    "chatgpt5_nano": ChatGPT5_Nano_Factory,
    "qwen2_5_7b": Qwen2_5_7B_Factory,
    "qwen2_5_vl_7b": Qwen2_5_VL_7B_Factory,
    "llama3_1_8b": Llama3_1_8B_Factory,
    "gemini_25_pro": Gemini25Pro_Factory,
    "gemini_31_pro": Gemini31Pro_Factory,
    "gemini_3_flash": Gemini3Flash_Factory,
    "glm_4_6v": GLM4_6V_Factory,
    "glm_4_6v_openrouter": GLM4_6V_OpenRouter_Factory,
    "qwen3_5_27b": Qwen3_5_27B_Factory,
    "qwen3_5_27b_fp8": Qwen3_5_27B_FP8_Factory,
    "qwen3_5_397b": Qwen3_5_397B_Factory,
    "llama3_2_11b_vision": Llama3_2_11B_Vision_Factory,
    "claude_sonnet": ClaudeSonnet_Factory,
    "claude_haiku": ClaudeHaiku_Factory,
    "gpt4o_mini": GPT4oMini_Factory,
    "kimi_k2_5": KimiK2_5_Factory,
    "gpt6_luna_uva": GPT6LunaUvA_Factory,
    "qwen3_6_uva": Qwen3_6UvA_Factory,
    "qwen3_5_uva": Qwen3_5UvA_Factory,
    "qwen3_5_9b_ollama": Qwen3_5_9B_Ollama_Factory,
    "mistral_large_4_uva": MistralLarge4UvA_Factory,
    "mistral_small_3_2_uva": MistralSmall32UvA_Factory,
    "qwen2_5_vl_uva": Qwen25VLUvA_Factory,
}
