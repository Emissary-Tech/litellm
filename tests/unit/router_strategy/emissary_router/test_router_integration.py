import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.router_api import ChangeSet
from litellm.router_strategy.emissary_router.state import read_route_state
from litellm.router_strategy.emissary_router.usage_reporter import EmissaryUsageReporter
from litellm.types.router import RetryPolicy

ROUTER: Final = "emissary-coding"
EMISSARY_ROUTE: Final = "https://e.test/v1/route"
EMISSARY_USAGE: Final = "https://e.test/v1/route/d1/usage"
LEAK_MARKER: Final = "leak-check-marker"
MESSAGES: Final = [{"role": "user", "content": "Fix the failing test"}]
MAPPINGS: Final = (
    {"label": "haiku", "model_group": "claude-haiku"},
    {"label": "sonnet", "model_group": "claude-sonnet"},
    {"label": "opus", "model_group": "claude-opus"},
)
EVENT_TIMEOUT_SECONDS: Final = 5
INTERNAL_SERVER_ERROR: Final = "litellm.InternalServerError"
USAGE_POLL_STEPS: Final = 40
USAGE_POLL_SECONDS: Final = 0.05
USAGE_SETTLE_SECONDS: Final = 0.2


def ranked(*labels: str) -> Mapping[str, object]:
    return {"decision_id": "d1", "candidates": [{"model": label, "model_id": f"claude-{label}"} for label in labels]}


def deployment(group: str, reply: object, **params: object) -> dict[str, object]:
    return {
        "model_name": group,
        "litellm_params": {"model": f"anthropic/{group}-5-5", "api_key": "k", "mock_response": reply, **params},
    }


def targets(*haiku: dict[str, object]) -> list[dict[str, object]]:
    return [
        *(haiku or (deployment("claude-haiku", INTERNAL_SERVER_ERROR),)),
        deployment("claude-sonnet", "sonnet"),
        deployment("claude-opus", "opus"),
    ]


def marker(mappings: Sequence[Mapping[str, str]] = MAPPINGS, api_key: str = "k") -> dict[str, object]:
    return {
        "model_name": ROUTER,
        "litellm_params": {
            "model": "auto_router/emissary",
            "api_key": api_key,
            "api_base": "https://e.test",
            "emissary_router_config": {"router_model": "router-1", "models": list(mappings), "default": "opus"},
        },
    }


def llm_router(
    *, retry_policy: bool, haiku: Sequence[dict[str, object]] = (), api_key: str = "k"
) -> litellm.Router:
    return litellm.Router(
        model_list=[*targets(*haiku), marker(api_key=api_key)],
        fallbacks=[{ROUTER: ["claude-opus"]}],
        model_group_retry_policy={ROUTER: RetryPolicy(InternalServerErrorRetries=2)} if retry_policy else {},
    )


async def served(router: litellm.Router) -> object:
    response: Final = await router.acompletion(model=ROUTER, messages=MESSAGES)
    return response.choices[0].message.content  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming response


class SuccessCapture(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: Final[asyncio.Queue[dict[str, object]]] = asyncio.Queue()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.events.put_nowait(kwargs)

    async def next_event(self) -> dict[str, object]:
        return await asyncio.wait_for(self.events.get(), timeout=EVENT_TIMEOUT_SECONDS)


def captured() -> SuccessCapture:
    capture: Final = SuccessCapture()
    litellm.logging_callback_manager.add_litellm_callback(capture)
    return capture


async def eventually_called(route: respx.Route) -> bool:
    for _ in range(USAGE_POLL_STEPS):
        if route.called:
            return True
        await asyncio.sleep(USAGE_POLL_SECONDS)
    return route.called


def usage_reporters() -> list[str]:
    return [callback.router_model_name for callback in litellm.callbacks if isinstance(callback, EmissaryUsageReporter)]


def logged_params(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    params: Final = kwargs["litellm_params"]
    assert isinstance(params, dict)
    return params


@pytest.fixture
def emissary_http(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> respx.MockRouter:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return respx_mock


@pytest.mark.asyncio
async def test_with_retry_policy_retry_serves_next_candidate(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku", "sonnet", "opus"))

    assert await served(llm_router(retry_policy=True)) == "sonnet"
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_without_retry_policy_first_failure_goes_to_router_fallback(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku", "sonnet", "opus"))
    capture: Final = captured()

    assert await served(llm_router(retry_policy=False)) == "opus"
    state: Final = read_route_state(logged_params(await capture.next_event()))

    assert route.call_count == 1
    assert state is not None
    assert state.calls == 1


@pytest.mark.asyncio
async def test_order_levels_do_not_advance_the_list(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku", "sonnet", "opus"))
    capture: Final = captured()
    haiku: Final = (
        deployment("claude-haiku", INTERNAL_SERVER_ERROR, order=1),
        deployment("claude-haiku", "haiku-2", order=2),
    )

    assert await served(llm_router(retry_policy=False, haiku=haiku)) == "haiku-2"
    state: Final = read_route_state(logged_params(await capture.next_event()))

    assert route.call_count == 1
    assert state is not None
    assert state.calls == 1


@pytest.mark.asyncio
async def test_emissary_down_serves_default(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).mock(side_effect=httpx.ConnectError("down"))
    capture: Final = captured()

    assert await served(llm_router(retry_policy=False)) == "opus"
    state: Final = read_route_state(logged_params(await capture.next_event()))

    assert route.called
    assert state is not None
    assert state.fallback_reason == "connection_error"
    assert [pick.model_group for pick in state.picks] == ["claude-opus"]


def test_self_routing_marker_is_rejected() -> None:
    to_itself: Final = ({"label": "self", "model_group": ROUTER}, {"label": "opus", "model_group": "claude-opus"})

    with pytest.raises(ValueError, match="Emissary cannot route to itself"):
        litellm.Router(model_list=[*targets(), marker(to_itself)])
    tolerant: Final = litellm.Router(model_list=[*targets(), marker(to_itself)], ignore_invalid_deployments=True)

    assert tolerant.registry().plugins("emissary") == {}
    assert ROUTER not in tolerant.get_model_names()


def test_model_list_rebuild_reregisters() -> None:
    router: Final = llm_router(retry_policy=False)
    assert list(router.registry().plugins("emissary")) == [ROUTER]

    router.set_model_list(targets())

    assert router.registry().plugins("emissary") == {}


@pytest.mark.asyncio
async def test_key_never_reaches_logs_or_metadata(emissary_http: respx.MockRouter) -> None:
    route: Final = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("sonnet", "opus"))
    capture: Final = captured()

    assert await served(llm_router(retry_policy=False, api_key=LEAK_MARKER)) == "sonnet"
    logged: Final = await capture.next_event()
    metadata: Final = logged_params(logged)["metadata"]
    standard: Final = logged["standard_logging_object"]
    assert isinstance(standard, dict)
    decision: Final = standard["metadata"]["routing_decision"]
    sent: Final = route.calls.last.request

    assert decision["router_type"] == "emissary"
    assert LEAK_MARKER not in json.dumps(metadata, default=str)
    assert LEAK_MARKER not in json.dumps(decision, default=str)
    assert sent.headers["authorization"] == f"Bearer {LEAK_MARKER}"
    assert LEAK_MARKER not in sent.content.decode()
    assert all(LEAK_MARKER not in value for name, value in sent.headers.items() if name != "authorization")


@pytest.mark.asyncio
async def test_streaming_success_reports_once_with_final_usage(emissary_http: respx.MockRouter) -> None:
    _ = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("sonnet", "opus"))
    usage: Final = emissary_http.post(EMISSARY_USAGE).respond(202)

    stream: Final = await llm_router(retry_policy=False).acompletion(model=ROUTER, messages=MESSAGES, stream=True)
    chunks: Final = [chunk async for chunk in stream]  # pyright: ignore[reportGeneralTypeIssues]  # a streaming response

    assert chunks
    assert await eventually_called(usage)
    await asyncio.sleep(USAGE_SETTLE_SECONDS)
    report: Final = json.loads(usage.calls.last.request.content)
    assert usage.call_count == 1
    assert report["model"] == "sonnet"
    assert report["status"] == 200
    assert report["usage"]["completion_tokens"] > 0


@pytest.mark.asyncio
async def test_router_fallback_reports_the_group_that_served(emissary_http: respx.MockRouter) -> None:
    _ = emissary_http.post(EMISSARY_ROUTE).respond(200, json=ranked("haiku", "sonnet"))
    usage: Final = emissary_http.post(EMISSARY_USAGE).respond(202)

    assert await served(llm_router(retry_policy=False)) == "opus"
    assert await eventually_called(usage)
    await asyncio.sleep(USAGE_SETTLE_SECONDS)
    assert usage.call_count == 1
    assert json.loads(usage.calls.last.request.content)["model"] == "opus"


def test_reporters_follow_router_lifecycle() -> None:
    router: Final = llm_router(retry_policy=False)
    assert usage_reporters() == [ROUTER]

    router.set_model_list([])
    assert usage_reporters() == []

    retired: Final = llm_router(retry_policy=False)
    assert usage_reporters() == [ROUTER]
    retired.retire()
    assert usage_reporters() == []


def test_deleting_the_marker_drops_its_reporter() -> None:
    router: Final = litellm.Router(model_list=[*targets(), {**marker(), "model_info": {"id": "emissary-marker"}}])
    assert usage_reporters() == [ROUTER]

    assert router.apply(ChangeSet(delete=["emissary-marker"])).deleted != [None]
    assert usage_reporters() == []
