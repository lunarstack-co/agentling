"""Append each tool-calling step to a JSON Lines trace, without an API key.

    uv run python -m examples.cli_step_trace

A plain-text answer doesn't trigger step callbacks, so the script ends with the
final_answer tool. The trace includes raw arguments and results: use synthetic
data here, and redact sensitive fields before tracing a real run.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from agentling import ActionStep, Agent, ChatMessage, Step, ToolCall, Usage, tool
from agentling.testing import ScriptedModel


@tool
def double(value: int) -> int:
    """Double an integer.

    Args:
        value: Integer to double.
    """
    return 2 * value


def _append_line(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as trace:
        trace.write(line + "\n")


def build_agent(trace_path: Path) -> Agent:
    """Build a scripted agent whose callback appends one JSON object per action."""
    number = 0

    async def write_step(step: Step) -> None:
        nonlocal number
        if not isinstance(step, ActionStep):
            return
        number += 1
        record = {
            "step": number,
            "tool_calls": [
                {"name": call.name, "arguments": call.arguments}
                for call in step.model_message.tool_calls
            ],
            "tool_results": [
                {
                    "name": result.name,
                    "content": result.content,
                    "is_error": result.is_error,
                }
                for result in step.tool_results
            ],
            "usage": asdict(step.usage) if step.usage is not None else None,
            "duration": step.duration,
        }
        await asyncio.to_thread(_append_line, trace_path, json.dumps(record))

    model = ScriptedModel(
        [
            ChatMessage(
                "assistant",
                tool_calls=[ToolCall("c1", "double", {"value": 21})],
                usage=Usage(8, 3),
            ),
            ChatMessage(
                "assistant",
                tool_calls=[ToolCall("c2", "final_answer", {"answer": "42"})],
            ),
        ]
    )
    return Agent(model=model, tools=[double], step_callbacks=[write_step])


async def main() -> None:
    with TemporaryDirectory() as directory:
        trace_path = Path(directory) / "trace.jsonl"
        await build_agent(trace_path).run("Double 21.")
        print(trace_path.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    asyncio.run(main())
