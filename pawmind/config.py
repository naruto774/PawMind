"""Configuration and OpenAI-compatible relay endpoint settings for PawMind."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PAWMIND_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PAWMIND_DIR / "config.local.json"
STAGE3_CHECKPOINT = PAWMIND_DIR.parent / "checkpoints/go2_stage3.pt"
STAGE3_SHA256 = "ed00bb2c39f73b69fd8d96e492d9b6310c7b8d9a09d514585d96e015ca8e1a65"


def normalize_chat_completions_url(base_url: str) -> str:
  """Normalize any relay URL form into a valid ``/chat/completions`` URL.

  Accepts:
  - ``https://relay.example.com`` -> ``https://relay.example.com/v1/chat/completions``
  - ``https://relay.example.com/v1`` -> ``https://relay.example.com/v1/chat/completions``
  - ``https://relay.example.com/api/paas/v4`` -> ``https://relay.example.com/api/paas/v4/chat/completions``
  - ``https://relay.example.com/compatible-mode/v1/`` -> ``https://relay.example.com/compatible-mode/v1/chat/completions``
  - ``https://relay.example.com/v1/chat/completions`` -> unchanged
  """
  url = base_url.strip().rstrip("/")
  if not url:
    return ""
  if not url.startswith(("http://", "https://")):
    url = "https://" + url
  lower = url.lower()
  if lower.endswith("/chat/completions"):
    return url
  if lower.endswith("/completions"):
    return url
  # Detect API version or compatibility suffixes, e.g. /v1 or /compatible-mode/v1.
  last_seg = url.rsplit("/", 1)[-1].lower()
  if (
    (len(last_seg) >= 2 and last_seg[0] == "v" and last_seg[1:].isdigit())
    or "compatible-mode" in lower
    or "/api/paas/" in lower
  ):
    return f"{url}/chat/completions"
  return f"{url}/v1/chat/completions"


def mask_api_key(api_key: str) -> str:
  """Return a safely masked preview of an API key for logs/UI hints."""
  key = api_key.strip()
  if not key:
    return "(未填写)"
  if len(key) <= 10:
    return key[:2] + "***" + key[-2:]
  return f"{key[:6]}...{key[-4:]}"


@dataclass
class PawMindConfig:
  """Local Ollama / OpenAI-compatible LLM Brain and embodiment settings."""

  base_url: str = "http://127.0.0.1:11434/v1"
  api_key: str = ""
  model: str = "qwen2.5:7b"
  temperature: float = 0.6
  max_tokens: int = 320
  timeout_s: float = 45.0
  dog_name: str = "小爪"
  persona_hint: str = "一只聪明、粘人、有点调皮的机器小狗"
  react_to_events: bool = True
  event_cooldown_s: float = 8.0
  history_turns: int = 3

  @property
  def is_local_endpoint(self) -> bool:
    low = self.base_url.strip().lower()
    return any(h in low for h in ("127.0.0.1", "localhost", "[::1]"))

  @property
  def is_configured(self) -> bool:
    if not (self.base_url.strip() and self.model.strip()):
      return False
    return bool(self.api_key.strip()) or self.is_local_endpoint

  @property
  def completions_url(self) -> str:
    return normalize_chat_completions_url(self.base_url)

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> PawMindConfig:
    valid = {k for k in cls.__dataclass_fields__}
    filtered = {k: v for k, v in data.items() if k in valid and v is not None}
    return cls(**filtered)


def _read_dotenv_file(path: Path) -> dict[str, str]:
  """Minimal .env parser (no python-dotenv dependency required)."""
  if not path.exists():
    return {}
  out: dict[str, str] = {}
  for raw_line in path.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
      continue
    key, val = line.split("=", 1)
    key = key.strip()
    val = val.strip().strip('"').strip("'")
    if key:
      out[key] = val
  return out


def load_config(config_path: Path | None = None) -> PawMindConfig:
  """Load config with precedence: defaults < config.local.json < .env < process env."""
  cfg_data: dict[str, Any] = PawMindConfig().to_dict()
  path = config_path if config_path is not None else DEFAULT_CONFIG_PATH

  if path.exists():
    try:
      file_data = json.loads(path.read_text(encoding="utf-8"))
      if isinstance(file_data, dict):
        for k, v in file_data.items():
          if k in cfg_data and v is not None:
            cfg_data[k] = v
    except Exception as exc:
      print(f"[PawMind Config] Warning: failed to parse {path}: {exc}", flush=True)

  # Optional pawmind/.env fallback
  dotenv_vars = _read_dotenv_file(PAWMIND_DIR / ".env")

  def _env(names: tuple[str, ...]) -> str | None:
    for n in names:
      v = os.environ.get(n)
      if v is not None and v.strip():
        return v.strip()
    for n in names:
      v = dotenv_vars.get(n)
      if v is not None and v.strip():
        return v.strip()
    return None

  env_url = _env(("PAWMIND_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE"))
  env_key = _env(("PAWMIND_API_KEY", "OPENAI_API_KEY"))
  env_model = _env(("PAWMIND_MODEL", "OPENAI_MODEL"))
  env_temp = _env(("PAWMIND_TEMPERATURE",))
  env_timeout = _env(("PAWMIND_TIMEOUT_S",))

  if env_url:
    cfg_data["base_url"] = env_url
  if env_key:
    cfg_data["api_key"] = env_key
  if env_model:
    cfg_data["model"] = env_model
  if env_temp:
    try:
      cfg_data["temperature"] = float(env_temp)
    except ValueError:
      pass
  if env_timeout:
    try:
      cfg_data["timeout_s"] = float(env_timeout)
    except ValueError:
      pass

  return PawMindConfig.from_dict(cfg_data)


def save_config(cfg: PawMindConfig, config_path: Path | None = None) -> Path:
  """Persist config to pawmind/config.local.json (gitignored)."""
  path = config_path if config_path is not None else DEFAULT_CONFIG_PATH
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(
    json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
  )
  return path
