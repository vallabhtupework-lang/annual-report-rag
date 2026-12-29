import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arrag.config import Settings, rag_configured  # noqa: E402
from arrag.extractor import get_chat_model  # noqa: E402


@pytest.mark.parametrize("value", [None, "", "   ", "your-ai-studio-key"])
def test_missing_key_gives_clear_error(monkeypatch, value):
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    settings = Settings(llm_provider="gemini")

    assert not rag_configured(settings)
    with pytest.raises(ValueError, match="Gemini API key is missing. Set GOOGLE_API_KEY in a .env file, "
                                         "or switch Method to Regex baseline."):
        get_chat_model(settings)


def test_either_key_name_counts(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-value")

    assert rag_configured(Settings(llm_provider="gemini"))
