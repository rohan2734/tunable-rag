# core/model_spec.py
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass
class ModelSpec:
    name: str
    provider: str            # "open_source" | "paid" | "demo"
    model_id: str            # HF id or provider id
    model_cache: Optional[str] = None  # relative or absolute local path; required for open_source
    max_input_tokens: int = 2048
    chunk_size_min: int = 64
    chunk_size_max: int = 2048
    price_per_1k_tokens: float = 0.0
    notes: Optional[str] = None

class ModelRegistry:
    def __init__(self, specs: List[ModelSpec]):
        self._by_name = {s.name: s for s in specs}

    def list(self, base_dir: str = ".") -> List[Dict]:
        out = []
        for s in self._by_name.values():
            cache_ok = True
            if s.provider == "open_source":
                if not s.model_cache:
                    cache_ok = False
                else:
                    path = s.model_cache if os.path.isabs(s.model_cache) else os.path.join(base_dir, s.model_cache)
                    cache_ok = os.path.exists(path)
            out.append({
                "name": s.name,
                "provider": s.provider,
                "model_id": s.model_id,
                "model_cache": s.model_cache,
                "model_cache_ok": cache_ok,
                "max_input_tokens": s.max_input_tokens,
                "chunk_size_min": s.chunk_size_min,
                "chunk_size_max": s.chunk_size_max,
                "price_per_1k_tokens": s.price_per_1k_tokens,
                "notes": s.notes,
            })
        return out

    def get(self, name: str) -> Optional[ModelSpec]:
        return self._by_name.get(name)

    def register(self, spec: ModelSpec):
        self._by_name[spec.name] = spec

    def validate_caches(self, base_dir: str = ".") -> None:
        missing = []
        for spec in self._by_name.values():
            if spec.provider == "open_source":
                if not spec.model_cache:
                    missing.append((spec.name, "model_cache not set"))
                    continue
                path = spec.model_cache if os.path.isabs(spec.model_cache) else os.path.join(base_dir, spec.model_cache)
                if not os.path.exists(path):
                    missing.append((spec.name, path))
        if missing:
            msgs = []
            for (name, reason_or_path) in missing:
                if reason_or_path == "model_cache not set":
                    msgs.append(f"{name}: model_cache not set")
                else:
                    msgs.append(f"{name}: missing cache at {reason_or_path}")
            raise RuntimeError("ModelRegistry cache validation failed:\n" + "\n".join(msgs))
