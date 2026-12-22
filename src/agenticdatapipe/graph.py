import json
import time
from collections.abc import Callable
from itertools import pairwise
from typing import Any, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agenticdatapipe.config import Settings
from agenticdatapipe.contracts import Batch, PlannerCall, QualityReport, TransformPlan
from agenticdatapipe.kafka import KafkaBatchSource
from agenticdatapipe.operations import (
    execute_plan,
    profile_records,
    reference_plan,
    score_plan,
)
from agenticdatapipe.storage import persist_batch


class PipelineState(TypedDict, total=False):
    batch: dict[str, Any]
    profile: dict[str, Any]
    plan: dict[str, Any]
    result: dict[str, Any]
    quality: dict[str, Any]
    plan_score: dict[str, Any]
    attempts: int
    planner_calls: list[dict[str, Any]]
    report: dict[str, Any]


def _plan_with_openai(
    settings: Settings, state: PipelineState
) -> tuple[TransformPlan, PlannerCall]:
    llm = ChatOpenAI(
        model=settings.openai_model,
        temperature=0,
        # GPT-6 models accept temperature only with reasoning disabled
        reasoning_effort="none",
        max_retries=2,
        timeout=60,
    )
    structured = llm.with_structured_output(
        TransformPlan, method="json_schema", include_raw=True
    )
    started = time.perf_counter()
    response = structured.invoke(
        [
            (
                "system",
                (
                    "Choose bounded policies for bike station observations. Enable the "
                    "bikes_available alias only when alias_candidates is positive; canonical "
                    "num_bikes_available always takes precedence. Choose 900 seconds of "
                    "freshness grace only when within_freshness_grace is positive; otherwise "
                    "choose 0. Use last_reported as event time. Preserve invalid records "
                    "for quarantine and never invent measurements."
                ),
            ),
            (
                "human",
                json.dumps(
                    {
                        "profile": state["profile"],
                        "previous_issues": state.get("quality", {}).get("issues", []),
                    }
                ),
            ),
        ]
    )
    latency_seconds = time.perf_counter() - started
    if response["parsing_error"] is not None:
        raise response["parsing_error"]
    usage = response["raw"].usage_metadata
    return response["parsed"], PlannerCall(
        model=settings.openai_model,
        latency_seconds=latency_seconds,
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
    )


def build_graph(
    settings: Settings,
    fixture: bool = False,
    planner_override: Callable[[PipelineState], TransformPlan] | None = None,
) -> CompiledStateGraph:
    def scout(state: PipelineState) -> dict[str, Any]:
        Batch.model_validate(state["batch"])
        return {"attempts": 0, "planner_calls": []}

    def profiler(state: PipelineState) -> dict[str, Any]:
        return {
            "profile": profile_records(state["batch"]["records"], settings.stale_seconds)
        }

    def planner(state: PipelineState) -> dict[str, Any]:
        calls = state["planner_calls"]
        profile = state["profile"]
        has_candidates = profile["alias_candidates"] or profile["within_freshness_grace"]
        if planner_override:
            plan = planner_override(state)
        elif fixture or not has_candidates:
            # without candidates the executor rejects every plan but the reference one
            plan = reference_plan(profile)
        else:
            plan, call = _plan_with_openai(settings, state)
            calls = [*calls, call.model_dump()]
        return {
            "plan": TransformPlan.model_validate(plan).model_dump(),
            "attempts": state["attempts"] + 1,
            "planner_calls": calls,
        }

    def executor(state: PipelineState) -> dict[str, Any]:
        return {
            "result": execute_plan(
                records=state["batch"]["records"],
                plan=state["plan"],
                stale_seconds=settings.stale_seconds,
                profile=state["profile"],
            )
        }

    def validator(state: PipelineState) -> dict[str, Any]:
        result = state["result"]
        quality = QualityReport(
            input_rows=len(state["batch"]["records"]),
            accepted_rows=len(result["accepted"]),
            quarantined_rows=len(result["quarantine"]),
            duplicate_rows=result["duplicates"],
            alias_recovered_rows=result["alias_recovered"],
            grace_accepted_rows=result["grace_accepted"],
            issues=result["issues"],
            repairable=bool(result["issues"]),
        )
        if not quality.accepted_rows:
            quality.warnings.append("No usable station observations in this batch")
        if quality.grace_accepted_rows:
            quality.warnings.append("Some observations were accepted under freshness grace")
        score = score_plan(state["profile"], state["plan"])
        if score.ignored_alias_candidates:
            quality.warnings.append(
                f"Alias disabled despite {score.ignored_alias_candidates} alias-only observations"
            )
        if score.ignored_grace_candidates:
            quality.warnings.append(
                f"Grace disabled despite {score.ignored_grace_candidates} grace-eligible "
                "observations"
            )
        return {"quality": quality.model_dump(), "plan_score": score.model_dump()}

    def route(state: PipelineState) -> str:
        if state["quality"]["repairable"]:
            return "planner" if state["attempts"] <= settings.repair_limit else "failed"
        return "persist"

    def failed(state: PipelineState) -> dict[str, Any]:
        raise RuntimeError(f"Repair budget exhausted: {state['quality']['issues']}")

    def persist(state: PipelineState) -> dict[str, Any]:
        result = {
            **state["result"],
            "quality": state["quality"],
            "profile": state["profile"],
            "plan": state["plan"],
            "plan_score": state["plan_score"],
            "attempts": state["attempts"],
            "planner_calls": state["planner_calls"],
            "mode": "fixture" if fixture else "openai",
        }
        return {
            "report": persist_batch(settings, Batch.model_validate(state["batch"]), result)
        }

    graph = StateGraph(PipelineState)
    for name, function in (
        ("scout", scout),
        ("profiler", profiler),
        ("planner", planner),
        ("executor", executor),
        ("validator", validator),
        ("persist", persist),
        ("failed", failed),
    ):
        graph.add_node(name, function)
    chain = [START, "scout", "profiler", "planner", "executor", "validator"]
    for left, right in pairwise(chain):
        graph.add_edge(left, right)
    graph.add_conditional_edges(
        "validator", route, {n: n for n in ("planner", "persist", "failed")}
    )
    graph.add_edge("persist", END)
    graph.add_edge("failed", END)
    return graph.compile()


def run_batch(settings: Settings, fixture: bool = False) -> dict[str, Any]:
    source = KafkaBatchSource(settings)
    try:
        batch = source.read()
        if not batch.records:
            return {"status": "empty"}
        marker = settings.data_dir / "batches" / batch.batch_id / "report.json"
        if marker.exists():
            report = json.loads(marker.read_text(encoding="utf-8"))
        else:
            report = build_graph(settings, fixture).invoke({"batch": batch.model_dump()})["report"]
        source.commit(batch)
        return report
    finally:
        source.close()
