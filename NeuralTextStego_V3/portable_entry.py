"""Windows portable entry, including an offline acceptance test."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

from config import settings
from portable_runtime import PortableRuntime

PORTABLE_VERSION = "1.1"


async def self_test(root: Path):
    from methods.registry import create_method
    from utils.cover_generator import generate_cover_local
    from utils.file_handlers import save_text, load_text
    runtime = PortableRuntime(root)
    rows = []
    report = {"portable_version": PORTABLE_VERSION, "platform": platform.platform(), "python_embedded": platform.python_version(), "cases": rows}
    try:
        settings.ollama_base_url = await runtime.start()
        report["server"] = settings.ollama_base_url
        cases = [(kind, None) for kind in ("classic_whitespace", "classic_synonyms", "neural_rank", "neural_arithmetic", "neural_sampling")]
        long_prompt = "Защита информации сегодня включает шифрование данных и скрытие факта передачи. " * 160
        cases.append(("neural_rank", long_prompt))
        for kind, explicit_prompt in cases:
            method = create_method(kind, logits_provider="ollama", model="qwen2.5:3b")
            started = time.perf_counter()
            try:
                prompt = explicit_prompt or (generate_cover_local("Hi", kind, seed=42) if kind.startswith("classic") else "Information can be stored in")
                emb = await method.embed(secret="Hi", cover_text=prompt, prompt=prompt, use_marker=False)
                ext = await method.extract(stego_text=emb.text, prompt=prompt, use_marker=False) if emb.success else None
                row = {"method": kind, "success": bool(ext and ext.success and ext.secret == "Hi"),
                       "seconds": round(time.perf_counter() - started, 2), "message": emb.message}
                if explicit_prompt:
                    row["scenario"] = "long_context_over_old_2048_limit"
                if kind.startswith("classic") and emb.success:
                    row["formats"] = {}
                    for suffix in ("txt", "docx"):
                        path = root / "logs" / f"selftest_{kind}.{suffix}"
                        save_text(path, emb.text)
                        restored = await method.extract(stego_text=load_text(path), use_marker=False)
                        row["formats"][suffix] = restored.success and restored.secret == "Hi"
                    row["success"] = row["success"] and all(row["formats"].values())
                rows.append(row)
            finally:
                await method.close()
        from utils.cover_generator import ensure_cover_capacity
        for kind in ("classic_whitespace", "classic_synonyms"):
            for encrypted in (True, False):
                method = create_method(kind)
                password = "demo-password" if encrypted else None
                marker = not encrypted
                try:
                    secret = "КП 🔑"
                    cover = ensure_cover_capacity(generate_cover_local(secret, kind, seed=42), secret, kind, password=password)
                    emb = await method.embed(secret=secret, cover_text=cover, password=password, use_marker=marker)
                    ext = await method.extract(stego_text=emb.text, password=password, use_marker=marker) if emb.success else None
                    rows.append(dict(method=kind, encrypted=encrypted, marker=marker,
                        success=bool(ext and ext.success and ext.secret == secret), message=emb.message))
                finally:
                    await method.close()
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        runtime.stop()
    report["success"] = len(rows) == 10 and all(row["success"] for row in rows) and "error" not in report
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / "self-test.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    root = settings.project_root
    os.chdir(root)
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    from utils.logger import setup_logger
    setup_logger()
    if "--diagnostics" in sys.argv:
        import ctypes
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in ("total", "available", "page", "page_available", "virtual", "virtual_available", "extended")]
        memory = Memory()
        memory.length = ctypes.sizeof(memory)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
        report = dict(portable_version=PORTABLE_VERSION, os=platform.platform(), cpu=platform.processor(),
            ram_gb=round(memory.total / 2**30, 2), available_ram_gb=round(memory.available / 2**30, 2),
            disk_free_gb=round(shutil.disk_usage(root).free / 2**30, 2),
            runtime_present=(root / "runtime/ollama/ollama.exe").is_file(),
            model_manifest_present=(root / "models/manifests/registry.ollama.ai/library/qwen2.5/3b").is_file())
        (root / "logs/diagnostics.txt").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    if "--self-test" in sys.argv:
        report = asyncio.run(self_test(root))
        if "--no-dialog" not in sys.argv:
            from tkinter import messagebox
            messagebox.showinfo("Проверка комплекта", ("Все пять методов, шифрование и маркер прошли проверку." if report["success"] else
                "Проверка обнаружила проблему.") + "\nОтчёт: logs/self-test.json")
        return 0 if report["success"] else 1
    from ui.app import NeuralTextStegoApp
    from tkinter import messagebox
    runtime = PortableRuntime(root)
    app = NeuralTextStegoApp()
    app.title(f"NeuralTextStego — Portable {PORTABLE_VERSION}")

    async def start_server():
        settings.ollama_base_url = await runtime.start()
        return settings.ollama_base_url

    def ready(url, error):
        if error:
            app._set_status("Модель недоступна. Классические методы работают локально.")
            messagebox.showwarning("Локальная модель", str(error) + "\nКлассические методы доступны без модели.")
        else:
            app._set_status("Готово. Модель qwen2.5:3b включена; интернет не нужен.")
        if "--gui-smoke-test" in sys.argv:
            (root / "logs/gui-smoke.json").write_text(json.dumps(dict(window_created=True,
                server_ready=not bool(error), model=app._selected_model()), ensure_ascii=False), encoding="utf-8")
            app.after(500, app._close_app)

    def start():
        app._set_status("Запуск переносимой модели…")
        app._run_async(start_server(), ready)
    start()
    try:
        app.mainloop()
    finally:
        runtime.stop()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        if "--no-dialog" in sys.argv:
            (settings.project_root / "startup-error.txt").write_text(str(exc), encoding="utf-8")
        else:
            from tkinter import messagebox
            messagebox.showerror("Ошибка запуска", str(exc))
        raise
