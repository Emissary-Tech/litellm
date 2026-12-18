from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import pytest

import litellm
from litellm.router_strategy.emissary_router.client import EmissaryCallFailure, EmissaryRouteResponse
from litellm.router_strategy.emissary_router.config import EmissaryRouterConfig
from litellm.router_strategy.emissary_router.state import EmissaryPick, EmissaryRouteState, write_route_state
from litellm.router_strategy.emissary_router.usage_reporter import EmissaryUsageReporter, usage_payload
from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import EmissaryFallbackReason

ROUTER: Final = "emissary-a"
CONFIG: Final = EmissaryRouterConfig(
    router_model="router-1",
    models=(
        {"label": "claude-opus-5.5", "model_group": "claude-opus"},
        {"label": "claude-sonnet-5.5", "model_group": "claude-sonnet"},
    ),
    default="claude-opus-5.5",
)
GROUP_OF_DEPLOYMENT: Final = {"dep-sonnet": "claude-sonnet", "dep-plain": "gpt-plain"}
OPUS: Final = EmissaryPick(label="claude-opus-5.5", model_group="claude-opus")
SONNET: Final = EmissaryPick(label="claude-sonnet-5.5", model_group="claude-sonnet")
CHAT_USAGE: Final = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
Outcome = EmissaryCallFailure | Exception | None
Report = tuple[str, Mapping[str, object], float]


class FakeClient:
    def __init__(self, *outcomes: Outcome) -> None:
        self.outcomes: Final = list(outcomes)
        self.reports: Final[list[Report]] = []

    async def route(self, body: Mapping[str, object]) -> EmissaryRouteResponse | EmissaryCallFailure:
        raise AssertionError("the usage reporter never routes")

    async def report_usage(
        self, decision_id: str, payload: Mapping[str, object], timeout_s: float
    ) -> None | EmissaryCallFailure:
        self.reports.append((decision_id, payload, timeout_s))
        outcome: Final = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@dataclass(frozen=True)
class FakeRouter:
    client: FakeClient
    model_name: str = ROUTER
    config: EmissaryRouterConfig = CONFIG


class Sleeps:
    def __init__(self) -> None:
        self.seconds: Final[list[float]] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def reporter(client: FakeClient, sleeps: Sleeps | None = None) -> EmissaryUsageReporter:
    return EmissaryUsageReporter(FakeRouter(client), GROUP_OF_DEPLOYMENT.get, sleeps or Sleeps())


def route_state(
    *picks: EmissaryPick, calls: int = 1, decision_id: str | None = "d1", router: str = ROUTER
) -> EmissaryRouteState:
    return EmissaryRouteState(
        router_model_name=router,
        trace_id="t1",
        decision_id=decision_id,
        reason=None,
        picks=picks,
        warnings=(),
        fallback_reason=None if decision_id is not None else "connection_error",
        error_status=None,
        calls=calls,
    )


def stamped(state: EmissaryRouteState | None, **fields: object) -> dict[str, object]:
    container: Final = dict(fields)
    if state is not None:
        write_route_state(container, state)
    return container


def logged(state: EmissaryRouteState | None, deployment_id: str = "dep-sonnet") -> dict[str, object]:
    return {"litellm_params": stamped(state, model_info={"id": deployment_id})}


def chat_response() -> litellm.ModelResponse:
    return litellm.ModelResponse(usage=litellm.Usage(**CHAT_USAGE))


def rate_limited() -> litellm.RateLimitError:
    return litellm.RateLimitError(message="slow down", llm_provider="anthropic", model="claude-sonnet")


@pytest.mark.asyncio
async def test_success_reports_served_label_and_usage() -> None:
    client: Final = FakeClient()

    await reporter(client).async_log_success_event(logged(route_state(OPUS, SONNET)), chat_response(), None, None)

    assert client.reports == [("d1", {"model": "claude-sonnet-5.5", "usage": CHAT_USAGE, "status": 200}, 5.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("calls", "label"), [(1, "claude-opus-5.5"), (2, "claude-sonnet-5.5"), (5, "claude-sonnet-5.5")]
)
async def test_unknown_deployment_reports_last_served_pick(calls: int, label: str) -> None:
    client: Final = FakeClient()

    await reporter(client).async_log_success_event(
        logged(route_state(OPUS, SONNET, calls=calls), deployment_id="dep-gone"), chat_response(), None, None
    )

    assert [payload["model"] for _, payload, _ in client.reports] == [label]


@pytest.mark.asyncio
async def test_unmapped_served_group_reported_by_group_name() -> None:
    client: Final = FakeClient()

    await reporter(client).async_log_success_event(
        logged(route_state(OPUS), deployment_id="dep-plain"), chat_response(), None, None
    )

    assert [payload["model"] for _, payload, _ in client.reports] == ["gpt-plain"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "status"), [(rate_limited(), 429), (ValueError("no status"), 500)])
async def test_failure_hook_reports_status_and_empty_usage(error: Exception, status: int) -> None:
    client: Final = FakeClient()

    await reporter(client).async_post_call_failure_hook(
        stamped(route_state(OPUS, SONNET, calls=2)), error, UserAPIKeyAuth()
    )

    assert client.reports == [("d1", {"model": "claude-sonnet-5.5", "usage": {}, "status": status}, 5.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [None, route_state(OPUS, decision_id=None), route_state(OPUS, router="emissary-b")],
    ids=["no-state", "fallback-decision", "other-router"],
)
async def test_no_report_for_fallback_state_or_other_router(state: EmissaryRouteState | None) -> None:
    client: Final = FakeClient()
    usage_reporter: Final = reporter(client)

    await usage_reporter.async_log_success_event(logged(state), chat_response(), None, None)
    await usage_reporter.async_post_call_failure_hook(stamped(state), rate_limited(), UserAPIKeyAuth())

    assert client.reports == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["http_5xx", "timeout", "connection_error"])
async def test_retries_on_5xx_then_gives_up_without_raising(reason: EmissaryFallbackReason) -> None:
    client: Final = FakeClient(*(EmissaryCallFailure(reason, 503),) * 3)
    sleeps: Final = Sleeps()

    await reporter(client, sleeps).async_log_success_event(logged(route_state(OPUS)), chat_response(), None, None)

    assert len(client.reports) == 3
    assert sleeps.seconds == [0.5, 1.0]
    assert {timeout_s for _, _, timeout_s in client.reports} == {5.0}


@pytest.mark.asyncio
async def test_retry_stops_once_a_report_lands() -> None:
    client: Final = FakeClient(EmissaryCallFailure("http_5xx", 502), None)
    sleeps: Final = Sleeps()

    await reporter(client, sleeps).async_log_success_event(logged(route_state(OPUS)), chat_response(), None, None)

    assert len(client.reports) == 2
    assert sleeps.seconds == [0.5]


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["unauthorized", "invalid_response"])
async def test_does_not_retry_unauthorized(reason: EmissaryFallbackReason) -> None:
    client: Final = FakeClient(EmissaryCallFailure(reason, 401))
    sleeps: Final = Sleeps()

    await reporter(client, sleeps).async_log_success_event(logged(route_state(OPUS)), chat_response(), None, None)

    assert len(client.reports) == 1
    assert sleeps.seconds == []


@pytest.mark.asyncio
async def test_client_exception_never_escapes() -> None:
    client: Final = FakeClient(RuntimeError("boom"), RuntimeError("boom"))
    usage_reporter: Final = reporter(client)

    await usage_reporter.async_log_success_event(logged(route_state(OPUS)), chat_response(), None, None)
    await usage_reporter.async_post_call_failure_hook(stamped(route_state(OPUS)), rate_limited(), UserAPIKeyAuth())

    assert len(client.reports) == 2


def test_usage_payload_shapes() -> None:
    responses: Final = ResponsesAPIResponse(
        id="r1", created_at=0, output=[], usage=ResponseAPIUsage(input_tokens=7, output_tokens=3, total_tokens=10)
    )
    messages: Final = {"type": "message", "usage": {"input_tokens": 5, "output_tokens": 1}}

    assert usage_payload(chat_response()) == CHAT_USAGE
    assert usage_payload(responses) == {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    assert usage_payload(messages) == {"input_tokens": 5, "output_tokens": 1}
    assert usage_payload(None) == {}
