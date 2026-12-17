import json
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from .client import ModelClient


class GenerationState(TypedDict, total=False):
    messages: list[dict]
    raw: str
    attempt: int
    error: str
    result: dict


def build_graph(
    client: ModelClient,
    settings: dict,
    seed: int,
    max_attempts: int,
    validate: Callable[[str], dict],
    output: Path,
    response_format: str = "HTML",
    log_name: str = "attempts.jsonl",
) -> StateGraph[GenerationState, None, GenerationState, GenerationState]:
    def generate(state: GenerationState) -> dict:
        attempt = state.get("attempt", 0) + 1
        messages = list(state["messages"])
        if state.get("error"):
            if state.get("raw"):
                messages.append({"role": "assistant", "content": state["raw"]})
            messages.append(
                {
                    "role": "user",
                    "content": f"Исправь и верни полный {response_format}: "
                    + state["error"],
                }
            )
        try:
            response = client.complete(messages, settings, seed + attempt - 1)
        except (httpx.TransportError, httpx.HTTPStatusError) as failure:
            if isinstance(failure, httpx.HTTPStatusError) and (
                failure.response.status_code not in {429, 500, 502, 503, 504}
            ):
                raise
            response = {"error": str(failure)}
        with (output / log_name).open("a") as stream:
            stream.write(json.dumps(response, ensure_ascii=False) + "\n")
        if "error" in response:
            return {"attempt": attempt, "raw": "", "error": response["error"]}
        choice = response["choices"][0]
        raw = choice["message"].get("content") or ""
        error = ""
        if choice.get("finish_reason") != "stop":
            error = f"Incomplete response: {choice.get('finish_reason')}"
        return {"attempt": attempt, "raw": raw, "error": error}

    def check(state: GenerationState) -> dict:
        if state["error"]:
            return {}
        try:
            return {"result": validate(state["raw"]), "error": ""}
        except (ValueError, KeyError, TypeError) as error:
            return {"error": str(error)}

    def route(state: GenerationState) -> str:
        if state["error"] and state["attempt"] < max_attempts:
            return "generate"
        return END

    graph: StateGraph[
        GenerationState, None, GenerationState, GenerationState
    ] = StateGraph(GenerationState)
    graph.add_node("generate", generate)
    graph.add_node("validate_render", check)
    graph.add_edge(START, "generate")
    graph.add_edge("generate", "validate_render")
    graph.add_conditional_edges("validate_render", route)
    return graph
