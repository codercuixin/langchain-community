from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Mapping, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from langchain_core.outputs import GenerationChunk
from langchain_core.utils import convert_to_secret_str, get_from_dict_or_env, pre_init
from pydantic import ConfigDict, Field, PrivateAttr, SecretStr

from langchain_community.llms.utils import enforce_stop_tokens

DEFAULT_ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_ARK_MODEL = "doubao-seed-2-0-lite-260215"
DEFAULT_PREFIX_CACHE_TTL_SECONDS = 3600


@lru_cache(maxsize=1)
def _get_ark_stream_event_types() -> tuple[type[Any], ...]:
    """Get Ark SDK Responses API stream event types when available."""
    try:
        from volcenginesdkarkruntime.types.responses.response_completed_event import (
            ResponseCompletedEvent,
        )
        from volcenginesdkarkruntime.types.responses.response_text_delta_event import (
            ResponseTextDeltaEvent,
        )

        return (ResponseTextDeltaEvent, ResponseCompletedEvent)
    except ImportError:
        return ()


def _is_ark_response_text_delta_event(event: Any) -> bool:
    """Return whether the event is an Ark output text delta event."""
    sdk_types = _get_ark_stream_event_types()
    if sdk_types and isinstance(event, sdk_types[0]):
        return True

    event_type = getattr(event, "type", None)
    if event_type is None and isinstance(event, dict):
        event_type = event.get("type")
    return event_type in {"response.output_text.delta", "response.text.delta"} or (
        event.__class__.__name__
        in {"ResponseTextDeltaEvent", "ResponseOutputTextDeltaEvent"}
    )


def _is_ark_response_completed_event(event: Any) -> bool:
    """Return whether the event is an Ark completed event."""
    sdk_types = _get_ark_stream_event_types()
    if sdk_types and isinstance(event, sdk_types[1]):
        return True

    event_type = getattr(event, "type", None)
    if event_type is None and isinstance(event, dict):
        event_type = event.get("type")
    return event_type == "response.completed" or (
        event.__class__.__name__ == "ResponseCompletedEvent"
    )


class VolcEngineArkLLM(LLM):
    """Volcengine Ark Responses API LLM.

    This wrapper uses the official ``volcenginesdkarkruntime`` SDK and supports
    Ark Responses API prefix caching and session caching.

    Args:
        model: Ark model endpoint id.
        api_key: Ark API key. If omitted, reads ``ARK_API_KEY``.
        base_url: Ark runtime base URL. If omitted, reads ``ARK_BASE_URL``.
        session_cache: Whether to write each turn into Ark session cache and
            automatically chain calls with returned response ids.
        previous_response_id: Existing Ark response id to use as cached context.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        populate_by_name=True,
        protected_namespaces=(),
    )

    client: Any = None
    """Ark SDK client."""

    ark_api_key: Optional[SecretStr] = Field(default=None, alias="api_key")
    """Ark API key."""

    base_url: str = DEFAULT_ARK_BASE_URL
    """Ark runtime base URL."""

    model: str = DEFAULT_ARK_MODEL
    """Ark model endpoint id."""

    temperature: Optional[float] = None
    """Sampling temperature."""

    top_p: Optional[float] = None
    """Total probability mass of tokens to consider at each step."""

    max_output_tokens: Optional[int] = None
    """Maximum number of output tokens for the Responses API."""

    # Insert a system or developer message as the first instruction in the model context. When used with `previous_response_id`, instructions from the previous response are not inherited into the next response. This makes it easy to replace the system (or developer) message in a new response.
    # `instructions` cannot be used together with caching. When the `instructions` field is set, the current request can neither write to nor read from the cache, specifically:

    # - Setting `caching` to `{"type":"enabled"}` results in an error.
    # - Passing a `previous_response_id` associated with cached content causes the cached input (`cached_tokens`) to be `0`.
    instructions: Optional[str] = None
    """Optional top-level instructions inserted before the model input."""

    thinking: Optional[Dict[str, Any]] = Field(
        default_factory=lambda: {"type": "disabled"}
    )
    """Responses API thinking configuration."""

    reasoning: Optional[Dict[str, Any]] = None
    """Responses API reasoning configuration."""

    caching: Optional[Dict[str, Any]] = None
    """Responses API caching configuration."""

    store: Optional[bool] = None
    """Whether Ark stores this request for later ``previous_response_id`` use."""

    expire_at: Optional[int] = None
    """Unix timestamp when stored context/cache should expire."""

    prefix_cache: bool = False
    """Whether normal calls should create prefix cache entries."""

    session_cache: bool = False
    """Whether normal calls should maintain a cached session chain."""

    previous_response_id: Optional[str] = None
    """Existing response id to use as cached context."""

    text: Optional[Dict[str, Any]] = None
    """Responses API text output configuration."""

    tools: Optional[List[Dict[str, Any]]] = None
    """Responses API tool definitions."""

    tool_choice: Optional[Any] = None
    """Responses API tool selection mode or target."""

    max_tool_calls: Optional[int] = None
    """Maximum tool-calling rounds for a single response."""

    model_kwargs: Dict[str, Any] = Field(default_factory=dict)
    """Additional Responses API parameters."""

    _session_response_id: Optional[str] = PrivateAttr(default=None)
    """Local session cursor for automatic response chaining."""

    @property
    def lc_secrets(self) -> Dict[str, str]:
        """Map secret constructor arguments to environment variables."""
        return {"ark_api_key": "ARK_API_KEY"}

    @pre_init
    def validate_environment(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        """Validate credentials and initialize the Ark SDK client."""
        api_key = values.get("ark_api_key") or values.get("api_key")
        if api_key is not None:
            values["ark_api_key"] = convert_to_secret_str(api_key)

        base_url = values.get("base_url")
        if not base_url or base_url == DEFAULT_ARK_BASE_URL:
            values["base_url"] = os.environ.get("ARK_BASE_URL", DEFAULT_ARK_BASE_URL)
        else:
            values["base_url"] = base_url

        if values.get("client") is not None:
            return values

        values["ark_api_key"] = convert_to_secret_str(
            get_from_dict_or_env(values, ["ark_api_key", "api_key"], "ARK_API_KEY")
        )
        try:
            from volcenginesdkarkruntime import Ark

            values["client"] = Ark(
                base_url=values["base_url"],
                api_key=values["ark_api_key"].get_secret_value(),
            )
        except ImportError:
            raise ImportError(
                "Could not import volcenginesdkarkruntime python package. "
                "Please install it with `pip install volcenginesdkarkruntime`."
            )
        return values

    @property
    def _llm_type(self) -> str:
        """Return type of LLM."""
        return "volcengine-ark"

    @property
    def _default_params(self) -> Dict[str, Any]:
        """Get default Responses API parameters."""
        params: Dict[str, Any] = {"model": self.model}
        if self.temperature is not None:
            params["temperature"] = self.temperature
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.max_output_tokens is not None:
            params["max_output_tokens"] = self.max_output_tokens
        if self.instructions is not None:
            params["instructions"] = self.instructions
        if self.reasoning is not None:
            params["reasoning"] = self.reasoning
        if self.text is not None:
            params["text"] = self.text
        if self.tools is not None:
            params["tools"] = self.tools
        if self.tool_choice is not None:
            params["tool_choice"] = self.tool_choice
        if self.max_tool_calls is not None:
            params["max_tool_calls"] = self.max_tool_calls
        return {**params, **self.model_kwargs}

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        """Get identifying parameters."""
        return {
            "model_name": self.model,
            "base_url": self.base_url,
            **self._default_params,
        }

    def reset_session(self, *, clear_previous_response_id: bool = False) -> None:
        """Reset the local cached session cursor.

        Args:
            clear_previous_response_id: Whether to also clear the configured seed
                ``previous_response_id``.
        """
        self._session_response_id = None
        if clear_previous_response_id:
            self.previous_response_id = None

    def create_prefix_cache(
        self,
        prefix: str,
        *,
        role: str = "system",
        store: bool = True,
        expire_at: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """Create an Ark prefix cache and return its response id.

        The returned id is saved as ``previous_response_id`` so following calls can
        reuse the cached prefix. Ark requires the prefix input to be at least 256
        tokens and does not support streaming when creating a prefix cache.

        Args:
            prefix: Long reusable context to cache.
            role: Message role used for the cached prefix.
            store: Whether Ark stores the prefix response. Must be `True`.
            expire_at: Unix timestamp when the cache should expire. Defaults to
                one hour from the current time when omitted.
            **kwargs: Additional Responses API parameters for this request.

        Returns:
            The Ark response id that references the prefix cache.

        Raises:
            ValueError: If `store` is not `True`, or if Ark does not return a
                response id.
        """
        if store is not True:
            raise ValueError("Ark prefix cache creation requires `store=True`.")

        resolved_expire_at = (
            expire_at or int(time.time()) + DEFAULT_PREFIX_CACHE_TTL_SECONDS
        )
        input_items = kwargs.pop("input", [{"role": role, "content": prefix}])
        caching = dict(kwargs.pop("caching", self.caching) or {"type": "enabled"})
        caching["prefix"] = True
        request = self._build_request(
            "",
            input=input_items,
            caching=caching,
            prefix_cache=True,
            store=True,
            expire_at=resolved_expire_at,
            include_previous_response_id=False,
            **kwargs,
        )
        response = self.client.responses.create(**request)
        response_id = self._extract_response_id(response)
        if response_id is None:
            raise ValueError("Ark prefix cache response did not include an id.")
        self.previous_response_id = response_id
        self._session_response_id = response_id
        return response_id

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Call the Ark Responses API."""
        session_cache = kwargs.get("session_cache", self.session_cache)
        request = self._build_request(prompt, **kwargs)
        response = self.client.responses.create(**request)
        response_id = self._extract_response_id(response)
        self._remember_response_id(response_id, session_cache=session_cache)

        text = self._extract_response_text(response)
        if stop is not None:
            text = enforce_stop_tokens(text, stop)
        return text

    def _stream(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        """Stream generated text from the Ark Responses API."""
        kwargs["stream"] = True
        session_cache = kwargs.get("session_cache", self.session_cache)
        request = self._build_request(prompt, **kwargs)
        stream = self.client.responses.create(**request)
        full_text = ""
        emitted_text = ""
        stop_reached = False
        for event in self._iter_response_stream(stream):
            response_id = self._extract_completed_response_id(event)
            self._remember_response_id(response_id, session_cache=session_cache)

            if stop_reached:
                continue

            text = self._extract_stream_delta(event)
            if text is None:
                continue

            full_text += text
            visible_text = (
                enforce_stop_tokens(full_text, stop) if stop is not None else full_text
            )
            stop_reached = visible_text != full_text
            delta_text = visible_text[len(emitted_text) :]
            emitted_text = visible_text
            if not delta_text:
                continue

            chunk = GenerationChunk(text=delta_text)
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    def _build_request(
        self,
        prompt: str,
        *,
        include_previous_response_id: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Build a Responses API request."""
        request = self._default_params
        input_items = kwargs.pop("input", None)
        if input_items is None:
            input_items = self._prompt_to_input(prompt)

        request["input"] = input_items

        prefix_cache = kwargs.pop("prefix_cache", self.prefix_cache)
        session_cache = kwargs.pop("session_cache", self.session_cache)

        previous_response_id = kwargs.pop("previous_response_id", None)
        if previous_response_id is None and include_previous_response_id:
            previous_response_id = self._get_previous_response_id(
                session_cache=session_cache
            )
        if previous_response_id is not None:
            request["previous_response_id"] = previous_response_id

        caching = self._resolve_caching(
            kwargs.pop("caching", None),
            prefix_cache=prefix_cache,
            session_cache=session_cache,
        )
        if caching is not None:
            request["caching"] = caching

        thinking = kwargs.pop("thinking", self.thinking)
        if thinking is not None:
            request["thinking"] = thinking

        store = kwargs.pop("store", self.store)
        if store is not None:
            request["store"] = store

        expire_at = kwargs.pop("expire_at", self.expire_at)
        if expire_at is not None:
            request["expire_at"] = expire_at

        request.update(kwargs)
        return {key: value for key, value in request.items() if value is not None}

    def _prompt_to_input(self, prompt: str) -> List[Dict[str, str]]:
        """Convert an LLM prompt into Responses API input items."""
        return [{"role": "user", "content": prompt}]

    def _get_previous_response_id(self, *, session_cache: bool) -> Optional[str]:
        """Get the response id that should seed the next call."""
        if session_cache and self._session_response_id is not None:
            return self._session_response_id
        return self.previous_response_id

    def _remember_response_id(
        self, response_id: Optional[str], *, session_cache: bool
    ) -> None:
        """Store a response id for session-cache chaining."""
        if response_id is not None and session_cache:
            self._session_response_id = response_id

    def _resolve_caching(
        self,
        caching: Optional[Dict[str, Any]],
        *,
        prefix_cache: bool,
        session_cache: bool,
    ) -> Optional[Dict[str, Any]]:
        """Resolve the Responses API caching payload."""
        if caching is not None:
            resolved = dict(caching)
        elif self.caching is not None:
            resolved = dict(self.caching)
        elif prefix_cache or session_cache:
            resolved = {"type": "enabled"}
        else:
            return None

        if prefix_cache:
            resolved["prefix"] = True
        return resolved

    def _extract_response_id(self, response: Any) -> Optional[str]:
        """Extract Ark response id from SDK or dict response objects."""
        if isinstance(response, dict):
            response_id = response.get("id")
        else:
            response_id = getattr(response, "id", None)
        return response_id if isinstance(response_id, str) else None

    def _extract_response_text(self, response: Any) -> str:
        """Extract generated text from SDK or dict response objects."""
        output_text = self._get_value(response, "output_text")
        if isinstance(output_text, str):
            return output_text

        output = self._get_value(response, "output")
        if isinstance(output, list):
            text_parts: List[str] = []
            for item in output:
                content = self._get_value(item, "content")
                if isinstance(content, list):
                    for block in content:
                        text = self._get_value(block, "text")
                        if isinstance(text, str):
                            text_parts.append(text)
            if text_parts:
                return "".join(text_parts)

        choices = self._get_value(response, "choices")
        if isinstance(choices, list) and choices:
            message = self._get_value(choices[0], "message")
            content = self._get_value(message, "content")
            if isinstance(content, str):
                return content

        return ""

    def _iter_response_stream(self, stream: Any) -> Iterator[Any]:
        """Iterate a sync SDK stream and close it if it is a context manager."""
        if hasattr(stream, "__enter__") and hasattr(stream, "__exit__"):
            with stream as events:
                yield from events
        else:
            yield from stream

    def _extract_stream_delta(self, event: Any) -> Optional[str]:
        """Extract a generated text delta from a Responses API stream event."""
        if not _is_ark_response_text_delta_event(event):
            return None

        delta = self._get_value(event, "delta")
        return delta if isinstance(delta, str) else None

    def _extract_completed_response_id(self, event: Any) -> Optional[str]:
        """Extract the final response id from a Responses API completed event."""
        if not _is_ark_response_completed_event(event):
            return None

        response = self._get_value(event, "response")
        return self._extract_response_id(response)

    def _get_value(self, value: Any, key: str) -> Any:
        """Read a key from a dict-like or SDK object."""
        if isinstance(value, dict):
            return value.get(key)
        return getattr(value, key, None)
