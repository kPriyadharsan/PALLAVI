"""Versioned prompt loader reading prompts from the repository `llm/prompts` directory."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

_VERSION_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")


class PromptLoadError(RuntimeError):
    """Raised when a requested prompt version cannot be loaded safely."""


@dataclass(frozen=True)
class LoadedPrompt:
    """Loaded prompt text paired with its explicit version identifier."""

    version: str
    content: str
    path: Path


class PromptLoader:
    """Loads versioned system prompts from disk without hardcoding prompt text."""

    def __init__(self, prompts_dir: str | Path) -> None:
        self.prompts_dir = Path(prompts_dir)

    def load_extraction_prompt(self, version: str = "v1") -> LoadedPrompt:
        """Loads `memory_extraction_<version>.txt` and verifies it against manifest metadata."""
        cleaned = version.strip()
        if not _VERSION_PATTERN.match(cleaned):
            raise PromptLoadError(f"invalid prompt version '{version}'")

        manifest_path = self.prompts_dir / "manifest.json"
        prompt_filename = f"memory_extraction_{cleaned}.txt"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                prompt_entry = manifest.get("prompts", {}).get(cleaned)
                if isinstance(prompt_entry, dict) and isinstance(prompt_entry.get("file"), str):
                    prompt_filename = prompt_entry["file"]
            except (OSError, json.JSONDecodeError) as exc:
                raise PromptLoadError(f"failed reading prompt manifest: {exc}") from exc

        prompt_path = (self.prompts_dir / prompt_filename).resolve()
        if self.prompts_dir.resolve() not in prompt_path.parents:
            raise PromptLoadError("prompt path escapes prompts directory")

        if not prompt_path.is_file():
            raise PromptLoadError(
                f"extraction prompt version '{cleaned}' not found at {prompt_path}"
            )

        text = prompt_path.read_text(encoding="utf-8").strip()
        if not text:
            raise PromptLoadError(f"extraction prompt '{cleaned}' is empty")

        return LoadedPrompt(version=cleaned, content=text, path=prompt_path)
