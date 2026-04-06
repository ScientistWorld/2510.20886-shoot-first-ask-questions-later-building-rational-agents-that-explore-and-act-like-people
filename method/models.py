"""
Model loading and inference utilities.

Supports both local HuggingFace models and OpenRouter API.
Uses local models when available (Qwen2.5-1.5B-Instruct, etc.)
"""

from __future__ import annotations

import os
import re
import json
from typing import Optional, List, Dict, Any
from pathlib import Path

# Try to import torch and transformers
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# Shared model paths
SHARED_MODELS = Path("/home/user/shared/models")
HF_CACHE = SHARED_MODELS / "hf"


if TORCH_AVAILABLE and TRANSFORMERS_AVAILABLE:
    class LocalModel:
        """Wrapper for local HuggingFace model inference."""

        def __init__(
            self,
            model_name: str,
            model_path: Optional[str] = None,
            device: str = "auto",
            max_tokens: int = 256,
            temperature: float = 0.7,
        ):
            self.model_name = model_name
            self.max_tokens = max_tokens
            self.temperature = temperature

            if not TRANSFORMERS_AVAILABLE:
                raise ImportError("transformers not installed. Install with: uv pip install --system transformers")
            if not TORCH_AVAILABLE:
                raise ImportError("torch not installed.")

            # Find the model
            if model_path is None:
                # Check shared models first
                candidates = [
                    SHARED_MODELS / model_name,
                    HF_CACHE / model_name,
                    str(SHARED_MODELS / model_name),
                    str(HF_CACHE / model_name),
                ]
                for cand in candidates:
                    if cand.exists():
                        model_path = str(cand)
                        break

            if model_path is None:
                raise FileNotFoundError(f"Model {model_name} not found in {SHARED_MODELS} or {HF_CACHE}")

            print(f"Loading model from {model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map=device,
            )
            self.model.eval()
            print(f"Model {model_name} loaded successfully")

        def generate(
            self,
            prompt: str,
            max_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            stop_strings: Optional[List[str]] = None,
        ) -> str:
            """Generate text from a prompt."""
            if max_tokens is None:
                max_tokens = self.max_tokens
            if temperature is None:
                temperature = self.temperature

            inputs = self.tokenizer(prompt, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            # Decode only the new tokens
            generated = outputs[0][inputs["input_ids"].shape[1]:]
            text = self.tokenizer.decode(generated, skip_special_tokens=True)

            # Optionally strip stop strings
            if stop_strings:
                for stop in stop_strings:
                    if stop in text:
                        text = text.split(stop)[0]

            return text.strip()
else:
    # Stub class when torch/transformers not available
    class LocalModel:
        def __init__(self, *args, **kwargs):
            raise ImportError("torch and/or transformers not available. Install with: uv pip install --system torch transformers")
        def generate(self, *args, **kwargs):
            raise ImportError("torch not available")


class OpenRouterModel:
    """Wrapper for OpenRouter API calls (fallback)."""

    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")

        if not self.api_key:
            raise ValueError("OpenRouter API key required. Set OPENROUTER_API_KEY env var.")

    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop_strings: Optional[List[str]] = None,
    ) -> str:
        """Generate text via OpenRouter API."""
        import urllib.request
        import urllib.error

        if max_tokens is None:
            max_tokens = self.max_tokens
        if temperature is None:
            temperature = self.temperature

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if stop_strings:
            body["stop"] = stop_strings

        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read())
                return data["choices"][0]["message"]["content"].strip()
        except urllib.error.URLError as e:
            raise RuntimeError(f"OpenRouter API error: {e}")


def load_model(
    model_name: Optional[str] = None,
    use_api: bool = False,
    **kwargs,
) -> Any:
    """
    Load a model by name.

    Priority:
    1. Local model from shared directory
    2. OpenRouter API (if use_api=True and API key available)
    3. HuggingFace hub (if local not found)
    """
    if model_name is None:
        model_name = "Qwen2.5-1.5B-Instruct"

    if use_api:
        return OpenRouterModel(model_name, **kwargs)
    else:
        return LocalModel(model_name, **kwargs)


def extract_xml_tag(text: str, tag: str) -> Optional[str]:
    """Extract content from <tag></tag> XML-style tags."""
    pattern = rf"<{tag}>\s*(.*?)\s*</{tag}>"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def extract_answer(text: str, answer_type: str = "default") -> Optional[str]:
    """
    Extract answer from model output based on answer type.

    Types:
    - "default": just the raw text
    - "yesno": extract Yes/No from <answer> tags
    - "coordinate": extract board coordinate like "A1" from <answer> tags
    - "question": extract question text from <answer> tags
    - "json": extract JSON from <answer> tags
    """
    if answer_type == "yesno":
        # Look for <answer>Yes</answer> or <answer>No</answer>
        tag_answer = extract_xml_tag(text, "answer")
        if tag_answer:
            tag_answer = tag_answer.lower()
            if "yes" in tag_answer:
                return "Yes"
            elif "no" in tag_answer:
                return "No"
        # Fallback: look for yes/no anywhere
        text_lower = text.lower()
        if "yes" in text_lower:
            return "Yes"
        elif "no" in text_lower:
            return "No"
        return None

    elif answer_type == "coordinate":
        tag_answer = extract_xml_tag(text, "answer")
        if tag_answer:
            return tag_answer.strip().upper()
        # Fallback: look for letter-digit patterns
        match = re.search(r"([A-Ha-h][1-8])", text)
        if match:
            return match.group(1).upper()
        return None

    elif answer_type == "question":
        tag_answer = extract_xml_tag(text, "answer")
        if tag_answer:
            return tag_answer.strip()
        # Fallback: return first sentence
        return text.strip().split("\n")[0]

    elif answer_type == "json":
        tag_answer = extract_xml_tag(text, "answer")
        if tag_answer:
            try:
                return json.loads(tag_answer)
            except json.JSONDecodeError:
                pass
        return None

    else:
        return text.strip()
