"""
Qwen3.6 / Qwen3.5 via the UvA LiteLLM proxy, reusing the gpt-6-luna client (retries, spend cap,
call recording, Langfuse tracing) and therefore FiF's ChatGPT5 client (prompts, images, text extraction).

The proxy serves these models from vLLM, which has no Responses API: the Responses-style payload
FiF builds is converted to a Chat Completions request, and the reply is wrapped back into an object
with the fields FiF reads (output_text, usage.input_tokens / output_tokens / reasoning tokens).
FiF's reasoning effort is passed as reasoning_effort (Qwen thinking; "low" in the paper's scripts).
The thinking text itself (reasoning_content) is not part of the answer.

The request is streamed: the UvA gateway (Azure Application Gateway) cuts any non-streamed request
after 90 s with a 504, and Qwen's thinking often takes longer than that. Streaming changes nothing in
what is sent to the model or what it answers; the chunks are joined into one reply. A stream that
breaks off midway is raised as a connection error, so the client's retry loop retries it.
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
from openai import APIConnectionError

from src.model.mllm.mllms.gpt6_luna_uva.client import GPT6LunaUvA_Client

_THINK = re.compile(r"<think>.*?</think>", re.S)


def _to_chat_messages(input_payload: List[Dict]) -> List[Dict]:
    msgs = []
    for msg in input_payload:
        parts = []
        for p in msg.get("content", []):
            if p.get("type") == "input_text":
                parts.append({"type": "text", "text": p.get("text", "")})
            elif p.get("type") == "input_image":
                parts.append({"type": "image_url", "image_url": {"url": p["image_url"]}})
        if msg.get("role") == "system":
            msgs.append({"role": "system", "content": "".join(x["text"] for x in parts if x["type"] == "text")})
        else:
            msgs.append({"role": msg.get("role", "user"), "content": parts})
    return msgs


class _ChatAsResponses:
    """Makes client.responses.with_raw_response.create(...) go through a streamed chat.completions call."""

    def __init__(self, openai_client, stream: bool = True, send_reasoning_effort: bool = True):
        self._c = openai_client
        self._stream = stream
        self._send_effort = send_reasoning_effort
        self.with_raw_response = self

    def create(self, *, model: str, input: List[Dict], reasoning: Optional[Dict[str, Any]] = None):
        kwargs: Dict[str, Any] = {}
        if self._send_effort and reasoning and reasoning.get("effort"):
            kwargs["reasoning_effort"] = reasoning["effort"]
        if not self._stream:   # plain request (models that answer well within the gateway's 90 s)
            raw = self._c.chat.completions.with_raw_response.create(
                model=model, messages=_to_chat_messages(input), **kwargs)
            r = raw.parse()
            text = (r.choices[0].message.content or "") if r.choices else ""
            return _Reply(raw.headers, r.model or model, text, r.usage)
        raw = self._c.chat.completions.with_raw_response.create(
            model=model, messages=_to_chat_messages(input), stream=True,
            stream_options={"include_usage": True}, **kwargs)
        text, usage, model_name = [], None, model
        try:
            for chunk in raw.parse():
                model_name = getattr(chunk, "model", None) or model_name
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                if chunk.choices and chunk.choices[0].delta.content:
                    text.append(chunk.choices[0].delta.content)
        except (httpx.HTTPError, ValueError) as exc:   # stream cut off midway → retried by the caller
            raise APIConnectionError(message=f"stream broke off: {type(exc).__name__}: {exc}",
                                     request=raw.http_request) from exc
        return _Reply(raw.headers, model_name, "".join(text), usage)


class _Reply:
    """The raw-response shape the gpt-6-luna client reads: .headers and .parse()."""

    def __init__(self, headers, model: str, text: str, usage):
        self.headers = headers
        self._model, self._text, self._usage = model, text, usage

    def parse(self):
        u = self._usage
        details = getattr(u, "completion_tokens_details", None) if u else None
        return SimpleNamespace(
            model=self._model,
            output_text=_THINK.sub("", self._text).strip(),
            usage=SimpleNamespace(
                input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                output_tokens=getattr(u, "completion_tokens", 0) or 0,   # includes thinking tokens
                input_tokens_details=None,
                output_tokens_details=SimpleNamespace(
                    reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0),
            ) if u else None,
        )


class QwenUvA_Client(GPT6LunaUvA_Client):
    _CFG_NAME = "qwen3_6_uva"

    def __init__(self) -> None:
        super().__init__()
        cfg = self._model_cfg
        self._client.responses = _ChatAsResponses(
            self._client, stream=cfg.get("stream", True),
            send_reasoning_effort=cfg.get("send_reasoning_effort", True))

    def initiate(self) -> dict:
        print(f"\n[QwenUvA_Client] Using model: {self._model_variant} via {self._client.base_url} "
              f"(chat completions; key spend cap: {self._max_key_spend})\n")
        return {"model_name": self._model_name, "model_variant": self._model_variant, "status": "initialized"}


_CLIENTS: Dict[str, type] = {}


def make_client(cfg_name: str) -> type:
    if cfg_name not in _CLIENTS:
        _CLIENTS[cfg_name] = type(f"QwenUvA_Client_{cfg_name}", (QwenUvA_Client,), {"_CFG_NAME": cfg_name})
    return _CLIENTS[cfg_name]
