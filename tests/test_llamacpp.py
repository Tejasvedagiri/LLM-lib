import asyncio

import httpx2
from conftest import Server, delta, sse

from llm_lib import Settings
from llm_lib.servers.detect import server_kind
from llm_lib.servers.llamacpp import AsyncLlamaCpp

# What llama-server b13077 answers, started with: -m Qwen4-35B-A3B-Q4_K_M.gguf --alias qwen4-35b-a3b
# -c 40000 -np 4 --kv-unified --mmproj ... (n_ctx is rounded up to a multiple of 256 per slot)
MODELS = {
    "object": "list",
    "data": [
        {
            "id": "qwen4-35b-a3b",
            "object": "model",
            "owned_by": "llamacpp",
            "meta": {"n_ctx": 40192, "n_ctx_train": 1048576, "ftype": "Q4_K - Medium"},
        }
    ],
}
PROPS = {
    "total_slots": 4,
    "model_path": "models/Qwen4-35B-A3B-Q4_K_M.gguf",
    "modalities": {"vision": True, "video": True, "audio": False},
}


def chat_ok() -> httpx2.Response:
    return httpx2.Response(200, content=sse(delta(content="ok")), headers={"content-type": "text/event-stream"})


def test_llama_server_is_detected():
    assert server_kind(MODELS) == "llamacpp"


def test_thinking_off_drops_reasoning_effort():
    # Qwen4's template raises on enable_thinking=false with any reasoning_effort (llama.cpp passes both to it)
    server = Server(chat_ok())
    server.client(Settings(provider="llamacpp", model="q", thinking=False, effort="low")).complete("s", "p")
    server.client(Settings(provider="llamacpp", model="q", thinking=True, effort="xhigh")).complete("s", "p")
    server.client(Settings(provider="llamacpp", model="q", effort="off")).complete("s", "p")
    off, on, effort_only = server.bodies()
    assert off["chat_template_kwargs"] == {"enable_thinking": False} and "reasoning_effort" not in off
    assert on["chat_template_kwargs"] == {"enable_thinking": True} and on["reasoning_effort"] == "xhigh"
    assert "chat_template_kwargs" not in effort_only and effort_only["reasoning_effort"] == "off"


def answering(seen: list[httpx2.Request]):
    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.path == "/v1/models":
            return httpx2.Response(200, json=MODELS)
        if request.url.path == "/props":
            return httpx2.Response(200, json=PROPS)
        return httpx2.Response(404)

    return handler


def test_models_and_loaded_context():
    seen: list[httpx2.Request] = []

    async def run():
        async with AsyncLlamaCpp(
            "http://h:8080/v1", api_key="k", transport=httpx2.MockTransport(answering(seen))
        ) as server:
            models = await server.models()
            return models, await server.loaded_context("qwen4-35b-a3b"), await server.loaded_context("other")

    models, context, other = asyncio.run(run())
    assert models == [
        {
            "id": "qwen4-35b-a3b",
            "type": "vlm",
            "state": "loaded",
            "context_length": 40192,
            "max_context_length": 1048576,
            "parallel": 4,
            "quantization": "Q4_K - Medium",
            "path": "models/Qwen4-35B-A3B-Q4_K_M.gguf",
        }
    ]
    assert (context, other) == (40192, None)
    assert {str(r.url) for r in seen} == {"http://h:8080/v1/models", "http://h:8080/props"}
    assert all(r.headers["Authorization"] == "Bearer k" for r in seen)


def test_unreachable_server_has_no_models():
    def down(request):
        raise httpx2.ConnectError("refused")

    async def run():
        async with AsyncLlamaCpp("http://h:8080/v1", transport=httpx2.MockTransport(down)) as server:
            return await server.models(), await server.loaded_context("x")

    assert asyncio.run(run()) == ([], None)
