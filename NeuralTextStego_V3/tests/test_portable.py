import asyncio
from pathlib import Path
from unittest.mock import Mock, AsyncMock

import pytest

from portable_runtime import PortableRuntime


def test_incomplete_portable_bundle_does_not_launch_process(tmp_path, monkeypatch):
    process = Mock()
    monkeypatch.setattr("portable_runtime.subprocess.Popen", process)
    with pytest.raises(RuntimeError, match="неполный"):
        asyncio.run(PortableRuntime(tmp_path).start())
    process.assert_not_called()


def test_portable_runtime_uses_own_models_and_stops_only_its_process(tmp_path, monkeypatch):
    binary = tmp_path / "runtime/ollama/ollama.exe"
    binary.parent.mkdir(parents=True)
    binary.touch()
    manifest = tmp_path / "models/manifests/registry.ollama.ai/library/qwen2.5/3b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    process = Mock(pid=999999, poll=Mock(return_value=None), wait=Mock())
    factory = Mock(return_value=process)
    monkeypatch.setattr("portable_runtime.subprocess.Popen", factory)
    killer = Mock()
    monkeypatch.setattr("portable_runtime.subprocess.run", killer)
    client = AsyncMock()
    response = Mock()
    response.json.return_value = {"models": [{"name": "qwen2.5:3b"}]}
    client.get.return_value = response
    client.__aenter__.return_value = client
    monkeypatch.setattr("portable_runtime.httpx.AsyncClient", Mock(return_value=client))
    runtime = PortableRuntime(tmp_path)
    url = asyncio.run(runtime.start())
    assert url.startswith("http://127.0.0.1:") and not url.endswith(":11434")
    assert factory.call_args.args[0] == [str(binary), "serve"]
    assert factory.call_args.kwargs["env"]["OLLAMA_MODELS"] == str(tmp_path / "models")
    assert factory.call_args.kwargs["env"]["OLLAMA_NO_CLOUD"] == "1"
    runtime.stop()
    assert killer.call_args.args[0] == ["taskkill", "/PID", "999999", "/T", "/F"]
    assert runtime.output is None


def test_windowed_logger_works_without_stderr(tmp_path, monkeypatch):
    from utils.logger import setup_logger, logger, settings
    monkeypatch.setattr("sys.stderr", None)
    monkeypatch.setattr(settings, "project_root", tmp_path)
    monkeypatch.setattr(settings, "log_file", Path("logs/test.log"))
    setup_logger()
    logger.info("Windowed build works")
    logger.remove()
    assert "Windowed build works" in (tmp_path / "logs/test.log").read_text(encoding="utf-8")
