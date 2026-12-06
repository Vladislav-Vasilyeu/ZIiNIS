"""Own portable Ollama process; never install software or stop an external server."""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import socket
import subprocess
import sys

import httpx


class PortableRuntime:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.process: subprocess.Popen | None = None
        self.output = None
        self.base_url = ""

    async def start(self) -> str:
        binary = self.root / "runtime/ollama/ollama.exe"
        manifest = self.root / "models/manifests/registry.ollama.ai/library/qwen2.5/3b"
        if not binary.is_file() or not manifest.is_file():
            raise RuntimeError("Комплект модели неполный. Скопируйте ВСЮ папку, включая runtime и models.")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env.update(OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_MODELS=str(self.root / "models"),
                   OLLAMA_NO_CLOUD="1", OLLAMA_NUM_PARALLEL="1", OLLAMA_MAX_LOADED_MODELS="1",
                   OLLAMA_CONTEXT_LENGTH="8192", OLLAMA_KEEP_ALIVE="10m")
        logs = self.root / "logs"
        logs.mkdir(exist_ok=True)
        self.output = (logs / "ollama-server.log").open("a", encoding="utf-8")
        self.process = subprocess.Popen([str(binary), "serve"], cwd=binary.parent, env=env,
            stdout=self.output, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                for _ in range(150):
                    if self.process.poll() is not None:
                        raise RuntimeError("Локальная модель не запустилась. Подробности: logs/ollama-server.log")
                    try:
                        response = await client.get(self.base_url + "/api/tags")
                        response.raise_for_status()
                        if any(item.get("name") == "qwen2.5:3b" for item in response.json().get("models", [])):
                            return self.base_url
                    except (httpx.HTTPError, ValueError):
                        pass
                    await asyncio.sleep(.2)
            raise RuntimeError("Локальный сервер не ответил за 30 секунд. Проверьте logs/ollama-server.log")
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            if sys.platform == "win32":
                try:
                    subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        creationflags=subprocess.CREATE_NO_WINDOW, timeout=15, check=False)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            else:
                self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.output:
            self.output.close()
            self.output = None
