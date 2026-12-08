"""What a llama.cpp llama-server is serving: its model, the context it was started with, its slots.

llama-server runs the one model given on its command line (`-m`), always loaded; it can't load,
switch or unload models on request. So unlike LM Studio there is only reading here:

- /v1/models: the model id (its `--alias`, else the file name), with `meta.n_ctx` (the context it
  was started with, `-c`) and `meta.n_ctx_train` (the most the model takes)
- /props: `total_slots` (`-np`), `modalities` (vision when started with `--mmproj`) and the chat template

    async with AsyncLlamaCpp("http://127.0.0.1:8080/v1") as server:
        await server.models()  # [{"id": "qwen4-35b-a3b", "type": "vlm", "state": "loaded", "context_length": 40192}]
"""

from __future__ import annotations

from typing import Any

import httpx2

from llm_lib.servers.lmstudio import server_root

DEFAULT_URL = "http://127.0.0.1:8080/v1"
PROBE_TIMEOUT_S = 10.0


def _models(listed: Any, props: Any) -> list[dict[str, Any]]:
    """/v1/models and /props -> one entry per served model, all loaded."""
    items = listed.get("data") if isinstance(listed, dict) else None
    props = props if isinstance(props, dict) else {}
    vision = bool((props.get("modalities") or {}).get("vision"))
    slots = props.get("total_slots")
    out = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or "id" not in item:
            continue
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        out.append(
            {
                "id": item["id"],
                "type": "vlm" if vision else "llm",
                "state": "loaded",
                "context_length": meta.get("n_ctx"),
                "max_context_length": meta.get("n_ctx_train"),
                "parallel": slots if isinstance(slots, int) else None,
                "quantization": meta.get("ftype"),
                "path": props.get("model_path"),
            }
        )
    return out


class AsyncLlamaCpp:
    """Reads llama-server's /v1/models and /props on an `httpx2.AsyncClient`."""

    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        *,
        api_key: str | None = None,
        http: httpx2.AsyncClient | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        self.root = server_root(base_url)
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._own = http is None
        self._http = http or httpx2.AsyncClient(timeout=PROBE_TIMEOUT_S, transport=transport)

    async def _get(self, path: str) -> Any:
        try:
            resp = await self._http.get(f"{self.root}{path}", headers=self.headers)
            return resp.json() if resp.status_code < 400 else None
        except (httpx2.HTTPError, ValueError):
            return None

    async def props(self) -> dict[str, Any]:
        """/props, or {} when the server doesn't answer it."""
        data = await self._get("/props")
        return data if isinstance(data, dict) else {}

    async def models(self) -> list[dict[str, Any]]:
        """The served model(s): id, type (llm / vlm), state ("loaded"), context_length (`-c`),
        max_context_length (trained), parallel (`-np`), quantization, path. [] when unreachable."""
        listed = await self._get("/v1/models")
        return _models(listed, await self.props()) if listed else []

    async def loaded_context(self, model: str) -> int | None:
        """The context `model` was started with (`-c`), or None when it isn't the one served."""
        found = next((m for m in await self.models() if m["id"] == model), None)
        context = found.get("context_length") if found else None
        return context if isinstance(context, int) and context > 0 else None

    async def aclose(self) -> None:
        if self._own:
            await self._http.aclose()

    async def __aenter__(self) -> AsyncLlamaCpp:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
