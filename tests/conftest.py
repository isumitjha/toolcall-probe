import os

import pytest

# Proxies are read when the module is imported, so set them before any test imports it. With
# them set, a request to this machine that went through a proxy would show in the tests.
os.environ["http_proxy"] = os.environ["https_proxy"] = "http://proxy.invalid:9"


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    """Tests never pick up an API key from the developer's own environment."""
    for name in ("TOOLCALL_PROBE_API_KEY", "OTHER_KEY"):
        monkeypatch.delenv(name, raising=False)
