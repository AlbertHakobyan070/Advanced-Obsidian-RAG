"""The SDK's low-level Server, wired to the catalog and the tools."""
from __future__ import annotations

import logging
import threading

import anyio
import mcp_types as types
from mcp.server.lowlevel import Server

from src.mcp_bridge import codemode
from src.mcp_bridge.catalog import norm_key
from src.mcp_bridge.client import Catalog, Services, ToolOutcome, call_route, fetch_catalog, timeout_for
from src.mcp_bridge.tools import (CODEMODE, DISPATCHERS, HEALTH, SERVE_ONLY_WHY, build_tool_list, health, resolve,
                                  validate)
from src.utils.branding import SERVICE_SLUG
from src.utils.config_loader import serve_only
from src.utils.http_guard import serve_only_routes
from src.utils.release import PRODUCT_VERSION

log = logging.getLogger(__name__)


class _State:
    """The catalog and the tools built from it, shared by every session."""

    def __init__(self, services: Services, cfg):
        self.services = services
        self.retry_s = float(cfg.get("mcp.startup_retry_s"))
        self.search_defaults = dict(cfg.get("mcp.search_defaults"))
        self.serve_only = serve_only(cfg)
        self.serve_only_routes = serve_only_routes(cfg)
        if self.serve_only:                           # :8051 refuses a search that asks for either
            for knob in ("hyde", "decompose"):
                self.search_defaults.pop(knob, None)
        self.codemode = codemode.limits_from(cfg)     # every key has a fallback: no block, no tool
        self.codemode_why: str | None = None          # why the tool is enabled but not listed
        self.catalog: Catalog | None = None
        self.tools: dict[str, types.Tool] = {}
        self._lock = threading.Lock()

    def refresh(self) -> list[types.Tool]:
        """The first call waits up to mcp.startup_retry_s for the services;
        while one is still missing, every later call tries it once more."""
        with self._lock:
            if self.catalog is None or self.catalog.missing:
                self.catalog = fetch_catalog(self.services,
                                             retry_s=self.retry_s if self.catalog is None else 0,
                                             wanted=("query",) if self.serve_only else ("query", "console"))
                if self.serve_only:                   # as the guard on :8051 will: reads, and the listed ones only
                    self.catalog.routes = {
                        key: r for key, r in self.catalog.routes.items() if r.tier == "read"
                        and (not self.serve_only_routes or norm_key(key) in self.serve_only_routes)}
                for service, why in self.catalog.missing.items():
                    log.warning("%s tools not loaded: %s", service, why)
                listing = None
                if self.codemode["enabled"]:
                    self.codemode_why = SERVE_ONLY_WHY if self.serve_only else codemode.unavailable(
                        self.codemode, self.catalog, self.services)
                    if self.codemode_why is None:
                        listing = (codemode.describe(self.codemode), self.codemode["max_script_chars"])
                    else:
                        log.warning("%s not loaded: %s", CODEMODE, self.codemode_why)
                self.tools = {t.name: t for t in build_tool_list(self.catalog, listing)
                              if not (self.serve_only and t.name in DISPATCHERS)}
            return list(self.tools.values())

    def schema_for(self, name: str):
        tool = self.tools.get(name)
        return tool.input_schema if tool else None

    def call(self, name: str, args: dict) -> ToolOutcome:
        # Clients list tools once per connection: a service missing then is retried here.
        if self.catalog is None or self.catalog.missing:
            self.refresh()
        with self._lock:                          # the pair refresh() assigned together
            catalog, tools, codemode_why = self.catalog, self.tools, self.codemode_why
        if name == HEALTH:
            return health(catalog, self.services, list(tools), codemode_why, self.serve_only)
        tool = tools.get(name)
        if tool is None:
            return ToolOutcome(True, f"no tool named {name!r} is loaded; noetrix_health says which "
                                     "tools loaded and why any did not")
        err = validate(tool.input_schema, args)
        if err:
            return ToolOutcome(True, f"{name}: invalid arguments: {err}")
        if name == CODEMODE:                      # no route of its own: before the route lookup
            return codemode.run_script(args["script"], catalog, self.services, self.codemode)
        target = resolve(catalog, name, args, self.search_defaults)
        if isinstance(target, ToolOutcome):
            return target
        route, params = target
        return call_route(route, params, self.services,
                          timeout=timeout_for(route, params, self.services.timeouts))


def build_server(services: Services, cfg) -> Server:
    state = _State(services, cfg)

    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=await anyio.to_thread.run_sync(state.refresh))

    async def call_tool(ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        # Everything is caught: a raised exception would reach the agent as a
        # protocol error instead of a result it can read.
        try:
            outcome = await anyio.to_thread.run_sync(state.call, params.name, params.arguments or {})
        except Exception as e:                        # noqa: BLE001 — reported as the result
            log.exception("tool %s failed", params.name)
            outcome = ToolOutcome(True, f"{params.name} failed inside the MCP server: {type(e).__name__}: {e}")
        return types.CallToolResult(content=[types.TextContent(type="text", text=outcome.text)],
                                    is_error=outcome.is_error)

    # get_tool_input_schema: over streamable HTTP the SDK would otherwise re-run
    # list_tools (and so re-fetch both services) on every call with arguments.
    return Server(SERVICE_SLUG, version=PRODUCT_VERSION, on_list_tools=list_tools,
                  on_call_tool=call_tool, get_tool_input_schema=state.schema_for)
