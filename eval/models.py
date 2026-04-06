"""Minimal model utilities for eval/ (avoids method/ import)."""
from __future__ import annotations
import re
import json
from typing import Optional


def _extract_xml_tag(text: str, tag: str) -> Optional[str]:
    """Extract content from <tag></tag> XML-style tags."""
    pattern = re.compile(rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL)
    match = pattern.search(text)
    if match:
        return match.group(1).strip()
    return None


def extract_answer(text: str, answer_type: str = "default") -> Optional[str]:
    """Extract answer from model output based on answer type."""
    if answer_type == "yesno":
        tag_answer = _extract_xml_tag(text, "answer")
        if tag_answer:
            tag_answer = tag_answer.lower()
            if "yes" in tag_answer:
                return "Yes"
            elif "no" in tag_answer:
                return "No"
        text_lower = text.lower()
        if "yes" in text_lower:
            return "Yes"
        elif "no" in text_lower:
            return "No"
        return None
    elif answer_type == "coordinate":
        tag_answer = _extract_xml_tag(text, "answer")
        if tag_answer:
            return tag_answer.strip().upper()
        match = re.search(r"([A-Ha-h][1-8])", text)
        if match:
            return match.group(1).upper()
        return None
    elif answer_type == "question":
        tag_answer = _extract_xml_tag(text, "answer")
        if tag_answer:
            return tag_answer.strip()
        return text.strip().split("\n")[0]
    elif answer_type == "default":
        return text.strip()
    return None
