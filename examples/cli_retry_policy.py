"""Report the wait before a rate-limited model turn is retried.

Runs offline with a scripted model:

    uv run python -m examples.cli_retry_policy
"""

from __future__ import annotations

import asyncio

from agentling import Agent, ChatMessage, ModelError, ModelRateLimitError, RetryPolicy
from agentling.testing import ScriptedModel


def print_retry(
    attempt: int, max_retries: int, error: ModelError, delay: float
) -> None:
    """Show the upcoming wait without logging the model request."""
    print(f"retry {attempt}/{max_retries} in {delay:.2f}s after {type(error).__name__}")


def build_agent() -> Agent:
    """Build an offline agent whose model asks for a short wait, then succeeds."""
    model = ScriptedModel(
        [
            ModelRateLimitError(retry_after=0.01),
            ChatMessage("assistant", "Done after one retry."),
        ]
    )
    # Disable jitter so the example always displays the same delay.
    retry = RetryPolicy(max_retries=2, base_delay=0.01, jitter=0, on_retry=print_retry)
    return Agent(model=model, retry=retry)


async def main() -> None:
    answer = await build_agent().start().run("Try once more.")
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
