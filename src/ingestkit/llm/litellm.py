"""litellm client: forced tool calls to any provider litellm knows."""

import asyncio
import importlib.util
import json
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import structlog
from attrs import define, field
lazy from tqdm.asyncio import tqdm

from nuikit.errors import ConfigError

from ingestkit.llm.base import LLMConfig, Prompt

log = structlog.stdlib.get_logger()

# What `check` asks the model to call: the smallest tool there is.
_PING_TOOL = {
    "name": "ping",
    "description": "Answer the ping.",
    "parameters": {"type": "object", "properties": {}},
}


@define
class LiteLLMClient:
    """Client of one model of one provider, hosted or self-hosted."""

    model: str
    # Kept out of the repr, which tracebacks and logs print.
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    max_concurrent_requests: int = 128
    max_retries: int = 5
    # Replaces litellm in tests; None: `litellm.acompletion`.
    complete: Callable[..., Awaitable[Any]] | None = None

    def check(self) -> None:
        _run(self._ping())

    async def _ping(self) -> None:
        """Send the kind of request steps send: one forced call of a tool."""
        import litellm

        try:
            # One retry: a wrong address or an empty quota should not take a minute.
            response = await self._request(
                "Call the ping tool.",
                system_prompt=None,
                tool=_PING_TOOL,
                max_retries=min(self.max_retries, 1),
            )
        except tuple(litellm.exceptions.LITELLM_EXCEPTION_TYPES) as e:
            raise ConfigError(
                f"the LLM {self.model} does not answer: {_reason(e)}; check "
                "LLM_MODEL_NAME, LLM_BASE_URL and the provider's key in .env"
            ) from e
        if _tool_arguments(response) is None:
            raise ConfigError(
                f"the LLM {self.model} answers without calling the tool it was told "
                "to call; use a model and an endpoint that support forced tool "
                "calls (`tool_choice`)"
            )

    def call_tool(
        self,
        prompts: Sequence[Prompt],
        *,
        tool: Mapping[str, Any],
        progress: str | None = None,
    ) -> list[dict[str, Any] | None]:
        return _run(self._call_all(prompts, tool=tool, progress=progress))

    async def _call_all(
        self,
        prompts: Sequence[Prompt],
        *,
        tool: Mapping[str, Any],
        progress: str | None,
    ) -> list[dict[str, Any] | None]:
        limit = asyncio.Semaphore(self.max_concurrent_requests)
        calls = [self._call(prompt, limit=limit, tool=tool) for prompt in prompts]
        # Answers come back in the order of the prompts, whichever finished first.
        return list(
            await tqdm.gather(
                *calls,
                desc=progress,
                # None lets tqdm show the bar on a terminal only.
                disable=None if progress else True,
                leave=False,
            )
        )

    async def _call(
        self,
        prompt: Prompt,
        *,
        limit: asyncio.Semaphore,
        tool: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        import litellm

        async with limit:
            try:
                response = await self._request(
                    prompt.user,
                    system_prompt=prompt.system,
                    tool=tool,
                    max_retries=self.max_retries,
                )
            except litellm.exceptions.AuthenticationError as e:
                raise ConfigError(
                    f"the LLM {self.model} refused the key: {_reason(e)}; "
                    "check the provider's key in .env"
                ) from e
            except tuple(litellm.exceptions.LITELLM_EXCEPTION_TYPES) as e:
                log.warning("llm_request_failed", error=_reason(e))
                return None
        return _tool_arguments(response)

    async def _request(
        self,
        prompt: str,
        *,
        system_prompt: str | None,
        tool: Mapping[str, Any],
        max_retries: int,
    ) -> Any:
        """Ask the model to call `tool` about `prompt`; return litellm's response."""
        messages = [{"role": "user", "content": prompt}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        complete = self.complete or _acompletion()
        return await complete(
            model=self.model,
            messages=messages,
            tools=[{"type": "function", "function": dict(tool)}],
            tool_choice={"type": "function", "function": {"name": tool["name"]}},
            api_key=self.api_key,
            base_url=self.base_url,
            num_retries=max_retries,
        )


def from_config(config: LLMConfig) -> LiteLLMClient | None:
    """Build the client `config` describes; None when it names no model."""
    if config.model is None:
        return None
    if importlib.util.find_spec("litellm") is None:
        raise ConfigError(
            f"the LLM {config.model} needs litellm, which is not installed; "
            "run `uv sync --extra llm`"
        )
    return LiteLLMClient(
        model=config.model,
        api_key=config.api_key.get_secret_value() if config.api_key else None,
        base_url=config.base_url,
        max_concurrent_requests=config.max_concurrent_requests,
        max_retries=config.max_retries,
    )


def _acompletion() -> Callable[..., Awaitable[Any]]:
    """Return litellm's completion call, with its advice printed on errors off."""
    import litellm

    litellm.suppress_debug_info = True
    return litellm.acompletion


def _reason(error: Exception) -> str:
    """Return the first line of an API error, without a trailing period."""
    return str(error).partition("\n")[0].rstrip(".")


def _tool_arguments(response: Any) -> dict[str, Any] | None:
    """Return the arguments of the first tool call; None unless a JSON object.

    Endpoints that only resemble the API answer with other shapes, such as a
    message without tool calls: all of them are None.
    """
    try:
        arguments = response.choices[0].message.tool_calls[0].function.arguments
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
    except AttributeError, IndexError, TypeError, ValueError:
        return None
    return arguments if isinstance(arguments, dict) else None


def _run[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """Run `coroutine` to its end, also where a loop already runs, as in a notebook."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()
