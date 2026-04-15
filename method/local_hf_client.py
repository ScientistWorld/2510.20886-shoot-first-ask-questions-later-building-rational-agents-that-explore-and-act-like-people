from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


_BACKEND_CACHE: Dict[str, "LocalHFBackend"] = {}
LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_ROOT = PROJECT_ROOT / "data" / "downloads" / "models"


def resolve_model_path(model_name: str) -> str:
    candidate = Path(model_name)
    if candidate.exists():
        return str(candidate)

    alias_roots = [
        LOCAL_MODEL_ROOT,
    ]
    for root in alias_roots:
        maybe = root / model_name
        if maybe.exists():
            return str(maybe)

    aliases = {
        "qwen2.5-1.5b-instruct": str(LOCAL_MODEL_ROOT / "Qwen2.5-1.5B-Instruct"),
        "qwen3-1.7b": str(LOCAL_MODEL_ROOT / "Qwen3-1.7B"),
    }
    key = model_name.lower()
    if key in aliases:
        return aliases[key]

    raise FileNotFoundError(
        f"Could not resolve local model path for '{model_name}'. "
        "Pass an absolute path or run scripts/download.sh to fetch a known model alias."
    )


@dataclass
class _Message:
    content: str


@dataclass
class _Choice:
    message: _Message


class _Completion:
    def __init__(self, model: str, content: str):
        self.model = model
        self.choices = [_Choice(message=_Message(content=content))]

    def model_dump(self) -> dict:
        return {
            "model": self.model,
            "choices": [{"message": {"content": self.choices[0].message.content}}],
        }


class LocalHFBackend:
    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        resolved = resolve_model_path(model_name)
        self.model_name = resolved
        self.torch = torch
        tokenizer_kwargs = {
            "local_files_only": True,
            "trust_remote_code": True,
        }
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                resolved,
                **tokenizer_kwargs,
            )
        except Exception as exc:
            LOGGER.warning(
                "Fast tokenizer load failed for %s; retrying with use_fast=False. Error: %s",
                resolved,
                exc,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                resolved,
                use_fast=False,
                **tokenizer_kwargs,
            )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs = {
            "local_files_only": True,
            "trust_remote_code": True,
            "device_map": "auto",
        }
        if torch.cuda.is_available():
            model_kwargs["torch_dtype"] = torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(
            resolved,
            **model_kwargs,
        )
        self.model.eval()

    def _build_inputs(self, messages: List[dict]):
        if hasattr(self.tokenizer, "apply_chat_template"):
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
            )
            return inputs.to(self.model.device)

        prompt = "\n\n".join(
            f"{message['role'].upper()}: {message['content']}" for message in messages
        )
        encoded = self.tokenizer(prompt, return_tensors="pt")
        return encoded["input_ids"].to(self.model.device)

    def generate(
        self,
        messages: List[dict],
        *,
        temperature: Optional[float] = None,
        max_new_tokens: int = 384,
    ) -> str:
        input_ids = self._build_inputs(messages)
        do_sample = temperature is not None and temperature > 0
        generation_kwargs = {
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = 0.95

        with self.torch.no_grad():
            output_ids = self.model.generate(**generation_kwargs)

        new_tokens = output_ids[0, input_ids.shape[-1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def get_backend(model_name: str) -> LocalHFBackend:
    resolved = resolve_model_path(model_name)
    if resolved not in _BACKEND_CACHE:
        _BACKEND_CACHE[resolved] = LocalHFBackend(resolved)
    return _BACKEND_CACHE[resolved]


class _CompletionsAPI:
    def create(
        self,
        *,
        model: str,
        messages: List[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> _Completion:
        backend = get_backend(model)
        content = backend.generate(
            messages,
            temperature=temperature,
            max_new_tokens=max_tokens or 384,
        )
        return _Completion(model=model, content=content)


class _ChatAPI:
    def __init__(self):
        self.completions = _CompletionsAPI()


class LocalHFClient:
    def __init__(self):
        self.chat = _ChatAPI()


def backend_from_env() -> str:
    return os.environ.get("BATTLESHIP_LLM_BACKEND", "local").lower()
