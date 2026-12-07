"""MCP connection and tool-execution management for CausalityAI."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import guardrails


logger = logging.getLogger(__name__)


class MCPClientError(RuntimeError):
    """Raised when MCP configuration or manager state is invalid."""


@dataclass(frozen=True)
class _ToolRoute:
    server_name: str
    session: Any
    original_name: str
    description: str
    schema: Mapping[str, Any]


class MCPClientManager:
    """Connect to MCP servers, expose discovered tools, and execute calls."""

    def __init__(
        self,
        *,
        server_configs: Sequence[Mapping[str, Any]] | None = None,
        tool_timeout: float = 30.0,
        connection_timeout: float = 15.0,
    ) -> None:
        if tool_timeout <= 0 or connection_timeout <= 0:
            raise ValueError("timeouts must be greater than zero")

        self.server_configs = (
            list(server_configs) if server_configs is not None else self.load_server_configs()
        )
        if any(not isinstance(config, Mapping) for config in self.server_configs):
            raise MCPClientError("server_configs must contain mapping objects.")
        self.tool_timeout = tool_timeout
        self.connection_timeout = connection_timeout
        self._exit_stack: AsyncExitStack | None = None
        self._sessions: dict[str, Any] = {}
        self._discovered_tools: dict[str, Any] = {}
        self._tool_registry: dict[str, _ToolRoute] = {}
        self._connection_failures: list[str] = []
        # Servers that timed out or failed during this question, with the reason. Later calls to
        # their tools fail at once instead of waiting tool_timeout again (Failure 3 test, Dec 2:
        # the model called a hung search_pubmed 3 times, 30 s each, despite the prompt rule).
        self._down_servers: dict[str, str] = {}
        self._connection_attempted = False
        self._closed = False

    @staticmethod
    def load_server_configs() -> list[Mapping[str, Any]]:
        raw = os.getenv("MCP_SERVERS_JSON")
        if not raw:
            return []
        try:
            configs = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MCPClientError("MCP_SERVERS_JSON must contain valid JSON.") from exc
        if not isinstance(configs, list) or any(not isinstance(item, dict) for item in configs):
            raise MCPClientError(
                "MCP_SERVERS_JSON must be a JSON array of server configuration objects."
            )
        return configs

    @property
    def connection_failures(self) -> tuple[str, ...]:
        """Connection and discovery issues for disclosure in the final answer."""
        return tuple(self._connection_failures)

    @property
    def down_servers(self) -> dict[str, str]:
        """Servers skipped for the rest of this question, with why they were marked down."""
        return dict(self._down_servers)

    @property
    def connected_servers(self) -> tuple[str, ...]:
        return tuple(self._sessions)

    async def connect(self) -> list[str]:
        """Connect to configured servers and discover their tools."""
        if self._closed:
            raise MCPClientError("This MCP client manager has been closed.")
        if self._connection_attempted:
            return list(self._sessions)
        self._connection_attempted = True
        if not self.server_configs:
            logger.warning("No MCP servers configured; set MCP_SERVERS_JSON or pass server_configs.")
            self._connection_failures.append(
                "No MCP servers are configured; PubMed literature and statistical evidence were not retrieved."
            )
            return []

        stack = AsyncExitStack()
        self._exit_stack = stack
        try:
            server_names = []
            for index, config in enumerate(self.server_configs):
                name = config.get("name", "mcp-server-{0}".format(index + 1))
                if not isinstance(name, str) or not name.strip():
                    raise MCPClientError("Each MCP server configuration needs a non-empty name.")
                server_names.append(name.strip())
            if len(server_names) != len(set(server_names)):
                raise MCPClientError("MCP server names in server_configs must be unique.")

            for index, config in enumerate(self.server_configs):
                name = config.get("name", "mcp-server-{0}".format(index + 1)).strip()
                # Each server gets its own exit stack, so a server that fails halfway through
                # connecting is cleaned up on its own instead of poisoning the shared stack.
                server_stack = AsyncExitStack()
                try:
                    session = await asyncio.wait_for(
                        self._connect_one(server_stack, name, config),
                        timeout=self.connection_timeout,
                    )
                    result = await asyncio.wait_for(
                        session.list_tools(), timeout=self.connection_timeout
                    )
                    tools = self._get(result, "tools", [])
                    if not isinstance(tools, list):
                        raise MCPClientError("MCP server returned an invalid tool list.")
                except (Exception, asyncio.CancelledError) as exc:
                    # An unreachable server surfaces as CancelledError from the transport's task
                    # group, which `except Exception` does not catch. Clean up and carry on.
                    try:
                        await server_stack.aclose()
                    except BaseException:  # the transport re-raises its connection error here
                        pass
                    detail = (
                        "server unreachable"
                        if isinstance(exc, asyncio.CancelledError)
                        else self._safe_error(exc)
                    )
                    message = "MCP server {0} unavailable: {1}".format(name, detail)
                    self._connection_failures.append(message)
                    logger.warning("%s", message)
                    continue
                stack.push_async_callback(server_stack.aclose)
                self._sessions[name] = session
                self._discovered_tools[name] = result
                for tool in tools:
                    self._register_tool(name, session, tool)
                logger.info("Connected to MCP server %s and discovered %d tools", name, len(tools))

            self._build_tool_registry()
            if not self._tool_registry:
                self._connection_failures.append(
                    "Configured MCP servers exposed no tools; no PubMed records or statistical results were retrieved."
                )
            return list(self._sessions)
        except Exception:
            await self.close()
            raise

    async def _connect_one(
        self, stack: AsyncExitStack, name: str, config: Mapping[str, Any]
    ) -> Any:
        transport = config.get("transport")
        if transport not in ("stdio", "sse", "streamable_http"):
            raise MCPClientError(
                "MCP server {0} must specify transport: stdio, sse, or streamable_http.".format(name)
            )

        try:
            from mcp import ClientSession
        except ImportError as exc:
            raise MCPClientError("The MCP Python SDK is required to connect to MCP servers.") from exc

        if transport == "stdio":
            command = config.get("command")
            args = config.get("args", [])
            if not isinstance(command, str) or not command:
                raise MCPClientError("stdio MCP server {0} needs a command.".format(name))
            if not isinstance(args, list) or any(not isinstance(arg, str) for arg in args):
                raise MCPClientError("stdio MCP server {0} args must be a list of strings.".format(name))
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client

            params = StdioServerParameters(
                command=command,
                args=args,
                env=config.get("env"),
                cwd=config.get("cwd"),
            )
            read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
        elif transport == "sse":
            url = config.get("url")
            if not isinstance(url, str) or not url:
                raise MCPClientError("SSE MCP server {0} needs a url.".format(name))
            from mcp.client.sse import sse_client

            read_stream, write_stream = await stack.enter_async_context(
                sse_client(url, headers=config.get("headers"))
            )
        else:
            url = config.get("url")
            if not isinstance(url, str) or not url:
                raise MCPClientError("Streamable HTTP MCP server {0} needs a url.".format(name))
            from mcp.client.streamable_http import streamablehttp_client

            streams = await stack.enter_async_context(
                streamablehttp_client(url, headers=config.get("headers"))
            )
            read_stream, write_stream = streams[0], streams[1]

        session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
        await asyncio.wait_for(session.initialize(), timeout=self.connection_timeout)
        return session

    def _register_tool(self, server_name: str, session: Any, tool: Any) -> None:
        name = self._get(tool, "name")
        if not isinstance(name, str) or not name:
            logger.warning("Ignoring MCP tool with missing/invalid name from %s", server_name)
            return
        schema = self._get(tool, "inputSchema", {})
        if not isinstance(schema, Mapping):
            logger.warning("Ignoring MCP tool %s from %s: invalid input schema", name, server_name)
            return
        description = self._get(tool, "description", "") or ""
        if not isinstance(description, str):
            description = str(description)
        self._tool_registry.setdefault(
            name,
            _ToolRoute(server_name, session, name, description, schema),
        )

    def _build_tool_registry(self) -> None:
        routes: list[tuple[str, _ToolRoute]] = []
        for server_name, session in self._sessions.items():
            tools = self._get(self._discovered_tools.get(server_name), "tools", [])
            for tool in tools:
                original_name = self._get(tool, "name")
                schema = self._get(tool, "inputSchema", {})
                if not isinstance(original_name, str) or not isinstance(schema, Mapping):
                    continue
                routes.append(
                    (
                        original_name,
                        _ToolRoute(
                            server_name=server_name,
                            session=session,
                            original_name=original_name,
                            description=str(self._get(tool, "description", "") or ""),
                            schema=schema,
                        ),
                    )
                )

        counts: dict[str, int] = {}
        for original_name, _ in routes:
            counts[original_name] = counts.get(original_name, 0) + 1
        registry: dict[str, _ToolRoute] = {}
        for original_name, route in routes:
            exposed_name = original_name
            if counts[original_name] > 1:
                exposed_name = "{0}__{1}".format(route.server_name, original_name)
            exposed_name = re.sub(r"[^A-Za-z0-9_]", "_", exposed_name)
            if not exposed_name or not (exposed_name[0].isalpha() or exposed_name[0] == "_"):
                exposed_name = "tool_" + exposed_name
            exposed_name = exposed_name[:64]
            if exposed_name in registry:
                raise MCPClientError(
                    "Unable to create a unique exposed name for MCP tool {0}.".format(original_name)
                )
            registry[exposed_name] = route
        self._tool_registry = registry

    def get_available_tools(self) -> list[dict[str, Any]]:
        """Return Gemini-independent tool definitions for the discovered tools."""
        return [
            {
                "name": name,
                "description": route.description or "MCP tool from {0}".format(route.server_name),
                "input_schema": self._json_safe(route.schema),
            }
            for name, route in self._tool_registry.items()
        ]

    async def call_tool(
        self, name: Any, arguments: Any
    ) -> tuple[dict[str, Any], str | None]:
        """Validate and execute a discovered tool, returning its result and any failure."""
        if not isinstance(name, str) or name not in self._tool_registry:
            error = "Rejected unknown MCP tool name: {0}".format(name)
            logger.warning("%s", error)
            return {"error": error}, error
        route = self._tool_registry[name]
        if route.server_name in self._down_servers:
            error = (
                "MCP tool {0} skipped: server {1} {2} earlier in this question, so its tools "
                "are not called again."
            ).format(name, route.server_name, self._down_servers[route.server_name])
            logger.warning("%s", error)
            return {"error": error}, error
        try:
            parsed_arguments = self._parse_arguments(arguments)
            self._validate_arguments(parsed_arguments, route.schema)
        except (ValueError, TypeError) as exc:
            error = "Rejected invalid arguments for MCP tool {0}: {1}".format(name, exc)
            logger.warning("%s", error)
            return {"error": error}, error
        # Guardrail: nothing secret or personal leaves the app in a tool call (search_pubmed goes to NCBI).
        verdict = guardrails.check_tool_arguments(parsed_arguments)
        if verdict.blocked:
            error = "Blocked by guardrails: MCP tool {0} call rejected because its {1}.".format(
                name, verdict.reason
            )
            logger.warning("Guardrail blocked MCP tool %s: %s", name, verdict.category)
            return {"error": error}, error

        logger.info("Executing MCP tool %s on server %s", name, route.server_name)
        try:
            result = await asyncio.wait_for(
                route.session.call_tool(route.original_name, parsed_arguments),
                timeout=self.tool_timeout,
            )
            normalized = self._normalize_result(result)
            # Guardrail: tool results (abstracts above all) are cleaned of secrets, personal data
            # and instruction-like text before the model reads them.
            normalized = guardrails.sanitize_tool_result(normalized)
            if normalized.get("isError"):
                message = "MCP tool {0} on {1} reported an error.".format(name, route.server_name)
                logger.warning("%s", message)
                return normalized, message
            logger.info("MCP tool %s completed successfully", name)
            return normalized, None
        except asyncio.TimeoutError:
            message = "MCP tool {0} on {1} timed out.".format(name, route.server_name)
            logger.warning("%s", message)
            self._down_servers[route.server_name] = "timed out"
            return {"error": message}, message
        except Exception as exc:
            message = "MCP tool {0} on {1} failed: {2}".format(
                name, route.server_name, self._safe_error(exc)
            )
            logger.error("MCP tool execution failed: %s (%s)", name, self._safe_error(exc))
            # A tool that reports its own error (isError above) leaves the server usable; an
            # exception here means the call itself broke, such as a dropped connection.
            self._down_servers[route.server_name] = "failed ({0})".format(exc.__class__.__name__)
            return {"error": message}, message

    @classmethod
    def _parse_arguments(cls, arguments: Any) -> dict[str, Any]:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise ValueError("arguments are not valid JSON") from exc
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise TypeError("arguments must be a JSON object")
        return arguments

    @classmethod
    def _validate_arguments(cls, arguments: Mapping[str, Any], schema: Mapping[str, Any]) -> None:
        cls._validate_value(arguments, schema, "$")

    @classmethod
    def _validate_value(cls, value: Any, schema: Mapping[str, Any], path: str) -> None:
        expected = schema.get("type")
        type_matches = {
            "object": lambda item: isinstance(item, Mapping),
            "array": lambda item: isinstance(item, list),
            "string": lambda item: isinstance(item, str),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
            "boolean": lambda item: isinstance(item, bool),
            "null": lambda item: item is None,
        }
        if isinstance(expected, str) and expected in type_matches and not type_matches[expected](value):
            raise TypeError("{0} must be {1}".format(path, expected))
        if "enum" in schema and value not in schema["enum"]:
            raise ValueError("{0} is not an allowed value".format(path))
        if isinstance(value, Mapping):
            required = schema.get("required", [])
            if isinstance(required, list):
                missing = [key for key in required if key not in value]
                if missing:
                    raise ValueError(
                        "{0} is missing required field(s): {1}".format(path, ", ".join(missing))
                    )
            properties = schema.get("properties", {})
            if isinstance(properties, Mapping):
                for key, child in value.items():
                    if key not in properties and schema.get("additionalProperties") is False:
                        raise ValueError("{0}.{1} is not allowed".format(path, key))
                    child_schema = properties.get(key)
                    if isinstance(child_schema, Mapping):
                        cls._validate_value(child, child_schema, "{0}.{1}".format(path, key))
        if isinstance(value, list) and isinstance(schema.get("items"), Mapping):
            for index, item in enumerate(value):
                cls._validate_value(item, schema["items"], "{0}[{1}]".format(path, index))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in schema and value < schema["minimum"]:
                raise ValueError("{0} must be at least {1}".format(path, schema["minimum"]))
            if "maximum" in schema and value > schema["maximum"]:
                raise ValueError("{0} must be at most {1}".format(path, schema["maximum"]))
        if isinstance(value, str):
            if "minLength" in schema and len(value) < schema["minLength"]:
                raise ValueError("{0} is too short".format(path))
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                raise ValueError("{0} is too long".format(path))

    @classmethod
    def _normalize_result(cls, result: Any) -> dict[str, Any]:
        structured = cls._get(result, "structuredContent")
        content = cls._get(result, "content", [])
        normalized: dict[str, Any] = {}
        if structured is not None:
            normalized["structuredContent"] = cls._json_safe(structured)
        if content:
            normalized["content"] = [cls._json_safe(block) for block in content]
        normalized["isError"] = bool(cls._get(result, "isError", False))
        if not normalized.get("content") and "structuredContent" not in normalized:
            normalized["result"] = cls._json_safe(result)
        return normalized

    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, Mapping):
            return {str(key): cls._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._json_safe(item) for item in value]
        if hasattr(value, "model_dump"):
            return cls._json_safe(value.model_dump(mode="json"))
        if hasattr(value, "dict"):
            return cls._json_safe(value.dict())
        if hasattr(value, "__dict__"):
            return cls._json_safe(
                {key: item for key, item in vars(value).items() if not key.startswith("_")}
            )
        return str(value)

    @staticmethod
    def _get(value: Any, key: str, default: Any = None) -> Any:
        if isinstance(value, Mapping):
            return value.get(key, default)
        return getattr(value, key, default)

    def _safe_error(self, exc: Exception) -> str:
        message = str(exc)
        secrets = []
        for config in self.server_configs:
            env = config.get("env", {})
            if isinstance(env, Mapping):
                secrets.extend(str(value) for value in env.values() if value)
            headers = config.get("headers", {})
            if isinstance(headers, Mapping):
                secrets.extend(str(value) for value in headers.values() if value)
        for secret in secrets:
            message = message.replace(secret, "[redacted]")
        return message[:500] or exc.__class__.__name__

    async def close(self) -> None:
        """Close all MCP connections; safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            except Exception as exc:
                logger.error("Error while closing MCP connections: %s", self._safe_error(exc))
            finally:
                self._exit_stack = None
        self._sessions.clear()
        self._discovered_tools.clear()
        self._tool_registry.clear()
