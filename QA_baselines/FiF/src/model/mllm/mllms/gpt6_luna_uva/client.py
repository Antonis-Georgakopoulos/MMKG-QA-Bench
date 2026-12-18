"""
gpt-6-luna via the UvA LiteLLM proxy, reusing FiF's own ChatGPT5 client unchanged
(same Responses API payload, system prompt, image handling, reasoning effort and text extraction).

What differs from ChatGPT5_Client:
    - endpoint, key and model name come from config/model/mllm/gpt6_luna_uva/_base.yaml and .env
    - retries on transient errors (rate limit, connection, timeout, 5xx)
    - a hard spending cap: every reply carries the proxy's running key spend (x-litellm-key-spend);
      once it passes max_key_spend_usd (or $FIF_MAX_KEY_SPEND) no further calls are made
    - every call is recorded (src/utils/llm_tracking.py: step, tokens, proxy cost, latency, error)
      and traced to Langfuse when configured
    - infer_list uses threads (ChatGPT5_Client's process pool hard-codes its own class)
"""

from __future__ import annotations

import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI, APIError, APIConnectionError, RateLimitError, APITimeoutError

from src.model.mllm.base_mllm import BaseMLLM
from src.model.mllm.mllms.chatgpt5.client import ChatGPT5_Client
from src.model.mllm.mllms.gpt6_luna_uva._base import GPT6LunaUvA
from src.model.mllm.data_structure.input import GenerationInput, GenerationParameters
from src.model.mllm.data_structure.output import GenerationOutput, GenMetadata
from src.utils.llm_tracking import calling_step, record_call, observation
from env import WORK_DIRECTORY


class BudgetExceeded(RuntimeError):
    # FiF's agents swallow LLM exceptions unless the message looks like a quota/rate error,
    # so the message says "quota" on purpose: the stop then reaches the evaluation runner.
    pass


def _read_env_key(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    env_path = os.path.join(WORK_DIRECTORY, ".env")
    if os.path.exists(env_path):
        with open(env_path) as fh:
            for line in fh:
                k, _, v = line.strip().partition("=")
                if k == name:
                    return v.strip().strip('"').strip("'")
    raise RuntimeError(f"{name} not found in the environment or {env_path}")


def _payload_for_trace(payload: List[Dict], image_paths: List[str]) -> List[Dict]:
    """Responses API payload with image data URLs replaced by their file paths."""
    out, img_iter = [], iter(image_paths or [])
    for msg in payload:
        content = []
        for part in msg.get("content", []):
            if part.get("type") == "input_image":
                content.append({"type": "input_image", "image": next(img_iter, "<image>")})
            else:
                content.append(part)
        out.append({"role": msg.get("role"), "content": content})
    return out


class GPT6LunaUvA_Client(ChatGPT5_Client, GPT6LunaUvA):

    _CFG_NAME = "gpt6_luna_uva"     # config/model/mllm/<this>/_base.yaml (subclasses for other proxy models)
    _spend_lock = threading.Lock()
    _budget_hit = False

    def __init__(self) -> None:
        BaseMLLM.__init__(self)
        self._model_name = self._CFG_NAME
        self._load_cfgs()
        cfg = self._model_cfg

        self._model_variant     = cfg.get("model_variant", "gpt-6-luna")
        self._timeout           = cfg.get("timeout", 300)
        self._reasoning_effort  = cfg.get("reasoning_effort", "low")
        self._pricing_table     = cfg.get("pricing_usd_per_mtok", {})
        self._max_retries       = int(cfg.get("max_retries", 4))

        cap = os.environ.get("FIF_MAX_KEY_SPEND", cfg.get("max_key_spend_usd"))
        self._max_key_spend     = float(cap) if cap not in (None, "") else None
        self.last_key_spend: Optional[float] = None
        self._tls = threading.local()

        self._client = OpenAI(
            api_key     = cfg.get("api_key") or _read_env_key(cfg.get("api_key_env", "UvA_API_KEY")),
            base_url    = cfg["base_url"],
            timeout     = self._timeout,
            max_retries = 0,
        )
        return

    def set_max_key_spend(self, cap: Optional[float]) -> None:
        self._max_key_spend = cap

    def initiate(self) -> dict:
        print(f"\n[GPT6LunaUvA_Client] Using model: {self._model_variant} via {self._client.base_url}"
              f" (key spend cap: {self._max_key_spend})\n")
        return {"model_name": self._model_name, "model_variant": self._model_variant, "status": "initialized"}

    # Keep the original image paths of this call (the payload only has data URLs) for tracing.
    def infer(self, gen_input: GenerationInput, parameters: GenerationParameters = None):
        self._tls.image_paths = list(gen_input.image_paths or [])
        self._tls.step = calling_step()
        try:
            return super().infer(gen_input, parameters)
        finally:
            self._tls.image_paths = []

    # ---- the API call: same request as ChatGPT5_Client._safe_generate, plus retries, cap, recording, tracing
    def _safe_generate(self, *, input_payload: List[Dict], reasoning: Optional[Dict[str, Any]] = None):
        step = getattr(self._tls, "step", None) or calling_step()
        image_paths = getattr(self._tls, "image_paths", [])
        reasoning = reasoning or {"effort": "low"}
        rec: Dict[str, Any] = {
            "step": step, "model": self._model_variant, "reasoning_effort": reasoning.get("effort"),
            "n_images": len(image_paths), "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
            "cost_usd": 0.0, "attempts": 0, "error": None, "time_s": 0.0,
        }
        if GPT6LunaUvA_Client._budget_hit:
            rec["error"] = "budget cap reached before the call"
            record_call(rec)
            raise BudgetExceeded("UvA key spend quota cap already reached; no more calls are made.")

        t0 = time.time()
        print(f"[llm] start {self._model_variant} step={step} images={len(image_paths)} "
              f"at {time.strftime('%H:%M:%S')}", flush=True)
        with observation(
            name=step, as_type="generation", model=self._model_variant,
            model_parameters={"reasoning_effort": reasoning.get("effort")},
            input=_payload_for_trace(input_payload, image_paths),
            metadata={"step": step, "images": image_paths},
        ) as gen:
            response, last = None, None
            for attempt in range(self._max_retries + 1):
                rec["attempts"] = attempt + 1
                try:
                    raw = self._client.responses.with_raw_response.create(
                        model       = self._model_variant,
                        input       = input_payload,
                        reasoning   = reasoning,
                    )
                    response = raw.parse()
                    cost = raw.headers.get("x-litellm-response-cost")
                    rec["cost_usd"] = float(cost) if cost else 0.0
                    self._check_spend(raw.headers.get("x-litellm-key-spend"))
                    break
                except BudgetExceeded as exc:
                    last = exc
                    break
                except (RateLimitError, APIConnectionError, APITimeoutError) as exc:
                    last = exc
                except APIError as exc:
                    last = exc
                    if getattr(exc, "status_code", None) in (400, 401, 403, 404):
                        break
                except Exception as exc:
                    last = exc
                    break
                print(f"[llm] attempt {attempt + 1} failed after {time.time() - t0:.1f}s: "
                      f"{type(last).__name__}: {str(last)[:200]}", flush=True)
                time.sleep(min(60, 3 * 2 ** attempt))

            rec["time_s"] = round(time.time() - t0, 3)
            if response is not None and getattr(response, "usage", None) is not None:
                u = response.usage
                rec["input_tokens"] = int(getattr(u, "input_tokens", 0) or 0)
                rec["output_tokens"] = int(getattr(u, "output_tokens", 0) or 0)
                rec["reasoning_tokens"] = int(getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", 0) or 0)
            if response is None:
                rec["error"] = f"{type(last).__name__}: {str(last)[:300]}" if last else "no response"
            if gen is not None:
                gen.update(
                    output=self._extract_text(response) if response is not None else None,
                    usage_details={"input": rec["input_tokens"], "output": rec["output_tokens"],
                                   "reasoning": rec["reasoning_tokens"]},
                    cost_details={"total": rec["cost_usd"]},
                    level="ERROR" if rec["error"] else "DEFAULT",
                    status_message=rec["error"],
                    metadata={"step": step, "images": image_paths, "attempts": rec["attempts"]},
                )
        record_call(rec)
        print(f"[llm] done  {self._model_variant} step={step} {rec['time_s']:.1f}s attempts={rec['attempts']} "
              f"in={rec['input_tokens']} out={rec['output_tokens']} reasoning={rec['reasoning_tokens']} "
              f"error={rec['error']}", flush=True)

        if isinstance(last, BudgetExceeded) and response is None:
            raise last
        if response is None:
            print(f"[warn] {self._model_variant} call failed ({rec['error']}) → returning empty answer")
        return response

    def _check_spend(self, spend_header: Optional[str]) -> None:
        if not spend_header:
            return
        spend = float(spend_header)
        with self._spend_lock:
            self.last_key_spend = spend
        if self._max_key_spend is not None and spend > self._max_key_spend:
            GPT6LunaUvA_Client._budget_hit = True   # sticky: later calls fail before reaching the API
            raise BudgetExceeded(f"UvA key spend ${spend:.2f} passed the quota cap ${self._max_key_spend:.2f}; stopping.")

    def _resolve_pricing_key(self, model_name: Optional[str]) -> Optional[str]:
        return self._model_variant

    # ---- batch calls with threads instead of ChatGPT5_Client's process pool
    def infer_list(
        self,
        gen_inputs: List[GenerationInput],
        parameters: GenerationParameters = None,
    ) -> Tuple[List[GenerationOutput], GenMetadata]:
        if not gen_inputs:
            return [], GenMetadata(num_inputs=0, batch_size=0, batch_iterations=0)
        workers = int(parameters.batch_size) if parameters and parameters.batch_size and parameters.batch_size > 1 else 1
        if workers == 1:
            return self._infer_list_sequential(gen_inputs, parameters)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda g: self.infer(g, parameters), gen_inputs))
        outputs = [r[0] for r in results]
        usages = [r[1].api_usage for r in results if r[1].api_usage is not None]
        total_time = sum(r[1].time or 0.0 for r in results)
        return outputs, GenMetadata(
            time=total_time, time_infer=total_time, num_inputs=len(outputs), batch_size=workers,
            batch_iterations=len(outputs), api_usage=self._aggregate_usage(usages) if usages else None,
        )
