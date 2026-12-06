"""Session-local capability evidence; network failures are never a negative capability."""
from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from typing import Literal

from providers.base import LogprobsUnsupportedError
from providers.factory import create_logits_provider


@dataclass(frozen=True)
class ModelCapability:
    status: Literal["yes", "no", "unknown"] = "unknown"
    reason: str = "Короткая проверка ещё не выполнялась."
    repeatable: bool | None = None

    @property
    def label(self) -> str:
        return {"yes": "да", "no": "нет", "unknown": "не проверено"}[self.status]

    def describe(self) -> str:
        repeat = {True: "два ответа совпали", False: "два ответа НЕ совпали", None: "повторяемость не проверена"}[self.repeatable]
        return f"logprobs: {self.label} · {repeat}. {self.reason}"


def known_capability(provider: str) -> ModelCapability:
    if provider == "groq":
        return ModelCapability("no", "Groq API не поддерживает logprobs/top_logprobs; доступна генерация контейнера.")
    return ModelCapability()


async def probe_model(provider_name: str, model: str, *, repeat: bool = False,
                      timeout: float = 10) -> ModelCapability:
    known = known_capability(provider_name)
    if known.status == "no":
        return known
    provider = create_logits_provider(provider_name, model=model)
    try:
        async def sample():
            result = await provider.next_token_distribution("The weather today is", top_k=20, temperature=0.8)
            if len(result) < 2 or any(not item.token or not math.isfinite(item.logprob) for item in result):
                raise ValueError("Недостаточно корректных кандидатов для кодирования битов.")
            return [(item.token, item.logprob) for item in result]

        first = await asyncio.wait_for(sample(), timeout)
        if not repeat:
            return ModelCapability("yes", "API вернул несколько токенов с настоящими logprobs.")
        try:
            second = await asyncio.wait_for(sample(), timeout)
        except asyncio.CancelledError:
            raise
        except Exception:
            return ModelCapability("yes", "Первый запрос вернул logprobs, повторный проверить не удалось.")
        same = first == second
        if same:
            reason = "Совпадение на одном контексте не гарантирует извлечение любого сообщения."
        elif [item[0] for item in first] == [item[0] for item in second]:
            reason = "Набор и порядок токенов совпали, численные оценки различаются."
        else:
            reason = "Изменился набор или порядок кандидатов. Нейросетевое извлечение может нарушаться."
        return ModelCapability("yes", reason, same)
    except LogprobsUnsupportedError as exc:
        return ModelCapability("no", str(exc))
    except asyncio.TimeoutError:
        return ModelCapability("unknown", "Тайм-аут проверки. Поддержка не определена; повторите позже.")
    except Exception as exc:
        return ModelCapability("unknown", f"Не удалось проверить: {exc}")
    finally:
        await provider.close()


async def probe_catalog(provider: str, models: list[str], *, progress=None) -> dict[str, ModelCapability]:
    limit = asyncio.Semaphore(1 if provider == "ollama" else 2)
    results = {}

    async def check(model):
        async with limit:
            result = await probe_model(provider, model)
            results[model] = result
            if progress:
                progress(len(results), len(models))

    await asyncio.gather(*(check(model) for model in models))
    return results
