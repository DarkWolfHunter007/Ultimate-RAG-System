import os
import json
import logging
from typing import Any, Optional, Literal
import tempfile
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

CONFIG_FILE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "system_config.json")

class CustomModel(BaseModel):
    id: str
    name: str
    provider: Literal["openrouter", "ollama"] = "openrouter"  # "openrouter" or "ollama"
    type: Literal["llm", "embedding"] = "llm"             # "llm" or "embedding"

def get_default_models() -> list[CustomModel]:
    return [
        CustomModel(id="google/gemini-2.0-flash-lite-001",    name="⚡ Gemini 2.0 Flash Lite",       provider="openrouter", type="llm"),
        CustomModel(id="meta-llama/llama-3.3-70b-instruct",   name="🧠 Llama 3.3 70B Instruct",      provider="openrouter", type="llm"),
        CustomModel(id="deepseek/deepseek-r1:free",           name="🔬 DeepSeek R1 (Free)",           provider="openrouter", type="llm"),
        CustomModel(id="anthropic/claude-3.5-sonnet",         name="🎭 Claude 3.5 Sonnet",            provider="openrouter", type="llm"),
        CustomModel(id="openai/gpt-4o-mini",                  name="⚡ GPT-4o Mini",                  provider="openrouter", type="llm"),
        CustomModel(id="llama3.2",                            name="🦙 Ollama Llama 3.2 (Local)",     provider="ollama",     type="llm"),
        CustomModel(id="mistral",                             name="🌋 Ollama Mistral (Local)",       provider="ollama",     type="llm"),
        CustomModel(id="nomic-embed-text",                    name="📐 Ollama Nomic Embed (Local)",   provider="ollama",     type="embedding"),
        CustomModel(id="nvidia/nemotron-3-embed-1b:free",     name="📐 Nemotron Embed 1B (Free)",     provider="openrouter", type="embedding"),
    ]

class SystemConfig(BaseModel):
    # API & Provider Config
    provider: Literal["openrouter", "ollama"] = Field(default="openrouter", description="openrouter or ollama")
    openrouter_api_key: str = Field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    ollama_base_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))

    # Selected Models & Dynamic Properties
    llm_model: str = Field(default="google/gemini-2.0-flash-lite-001")
    embedding_model: str = Field(default="nvidia/nemotron-3-embed-1b:free")
    embedding_dimension: Optional[int] = Field(default=None, description="Active embedding model vector dimension (e.g. 384, 1536, 2048)")

    @property
    def embedding_provider(self):
        return next((m.provider for m in self.custom_models
                     if m.type == "embedding" and m.id == self.embedding_model), self.provider)

    def public(self):
        return {**self.model_dump(exclude={"openrouter_api_key"}),
                "has_openrouter_key": bool(self.openrouter_api_key),
                "embedding_provider": self.embedding_provider}

    # Registered Models List
    custom_models: list[CustomModel] = Field(default_factory=get_default_models)

    # Retrieval Tuning Controls
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0, description="1.0 = Dense only, 0.0 = BM25 only")
    mmr_lambda: float = Field(default=0.5, ge=0.0, le=1.0, description="1.0 = Max relevance, 0.0 = Max diversity")
    top_k_candidates: int = Field(default=20, ge=5, le=100)
    top_n_final: int = Field(default=5, ge=1, le=20)

    # Feature Toggles
    enable_reranker: bool = Field(default=False)
    enable_hyde: bool = Field(default=False)
    strict_evidence: bool = Field(default=True)
    confirm_deletion: bool = Field(default=True)

class ConfigManager:
    """Central configuration manager for system settings."""

    def __init__(self):
        self.file_path = os.path.abspath(CONFIG_FILE_PATH)
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        self.config = self._load_from_file()

    def _load_from_file(self) -> SystemConfig:
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    # Refresh API key from env if empty in file
                    if not data.get("openrouter_api_key"):
                        data["openrouter_api_key"] = os.getenv("OPENROUTER_API_KEY", "")
                    return SystemConfig(**data)
            except Exception as e:
                logger.warning(f"Could not load config file ({e}). Initializing default config.")

        self.config = SystemConfig()
        self._save_to_file()
        return self.config

    def _save_to_file(self) -> None:
        data = self.config.model_dump()
        if data["openrouter_api_key"] == os.getenv("OPENROUTER_API_KEY"):
            data["openrouter_api_key"] = ""
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(self.file_path),
                                         delete=False) as tmp:
            json.dump(data, tmp, indent=2)
        os.replace(tmp.name, self.file_path)

    def update_config(self, updates: dict[str, Any]) -> SystemConfig:
        current_dict = self.config.model_dump()
        current_dict.update({k: v for k, v in updates.items() if v is not None or k == "embedding_dimension"})
        previous = self.config
        self.config = SystemConfig(**current_dict)
        try:
            self._save_to_file()
        except OSError:
            self.config = previous
            raise
        return self.config

    def add_model(self, model: CustomModel) -> SystemConfig:
        m = next((m for m in self.config.custom_models if m.id == model.id), None)
        if m:
            m.name, m.provider, m.type = model.name, model.provider, model.type
        else:
            self.config.custom_models.append(model)
        self._save_to_file()
        return self.config

    def remove_model(self, model_id: str) -> SystemConfig:
        self.config.custom_models = [m for m in self.config.custom_models if m.id != model_id]
        self._save_to_file()
        return self.config

    def reset_config(self, clear_credentials=False, clear_custom_models=False, keep_embedding=False):
        defaults = SystemConfig()
        if not clear_credentials:
            defaults.openrouter_api_key = self.config.openrouter_api_key
            defaults.ollama_base_url = self.config.ollama_base_url
        if not clear_custom_models:
            known = {m.id for m in defaults.custom_models}
            defaults.custom_models.extend(m for m in self.config.custom_models if m.id not in known)
        if keep_embedding:
            defaults.embedding_model = self.config.embedding_model
            defaults.embedding_dimension = self.config.embedding_dimension
            defaults.ollama_base_url = self.config.ollama_base_url
            defaults.custom_models = [m for m in defaults.custom_models if m.id != defaults.embedding_model]
            defaults.custom_models.extend(m for m in self.config.custom_models if m.id == defaults.embedding_model)
        return self.update_config(defaults.model_dump())

    def get_config(self) -> SystemConfig:
        if not self.config.openrouter_api_key:
            self.config.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "")
        return self.config
