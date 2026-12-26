import asyncio
import os
import re
from typing import Dict, List, Literal, Optional, Tuple
from urllib.parse import urlsplit

import requests
from pydantic import Field, JsonValue, field_validator

from atomic_agents import BaseIOSchema, BaseTool, BaseToolConfig
from atomic_agents.context import BaseDynamicContextProvider

DEFAULT_WORKER_URL = "http://127.0.0.1:37777"

_PRIVATE_BLOCK_RE = re.compile(r"<private\b[^>]*>(?:(?!</?private\b).)*?</private>", re.IGNORECASE | re.DOTALL)
_CLOSING_CONTEXT_TAG_RE = re.compile(r"</?claude-mem-context[^>]*>", re.IGNORECASE)
_HASH_ID_RE = re.compile(r"#(\d+)\b")

_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-(?:proj-|ant-[A-Za-z0-9_-]+-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[bpas]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}\b", re.IGNORECASE),
)

JsonObject = Dict[str, JsonValue]


class ClaudeMemError(Exception):
    """A Claude-Mem validation, transport, or protocol error."""


def _redact_text(text: str) -> str:
    """Redact nested <private> blocks and common secret patterns."""
    cleaned = text or ""
    while True:
        updated = _PRIVATE_BLOCK_RE.sub("[REDACTED]", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def sanitize_memory_text(text: str) -> str:
    """Redact <private> blocks and common secret patterns before saving."""
    cleaned = _redact_text(text)
    if not cleaned or cleaned == "[REDACTED]":
        return ""
    return cleaned


def sanitize_metadata_value(value: JsonValue) -> JsonValue:
    """Recursively redact strings inside metadata dicts and lists."""
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, dict):
        return {_redact_text(k) if isinstance(k, str) else k: sanitize_metadata_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_metadata_value(item) for item in value]
    return value


def parse_semantic_ids(context_text: str) -> List[int]:
    """Parse unique integer observation IDs from ``#<id>`` lines."""
    seen = set()
    ids: List[int] = []
    for match in _HASH_ID_RE.findall(context_text or ""):
        obs_id = int(match)
        if obs_id > 0 and obs_id not in seen:
            seen.add(obs_id)
            ids.append(obs_id)
    return ids


def filter_by_project(rows: List[dict], project: str) -> List[dict]:
    """Defensively drop rows whose explicit project differs from the active project."""
    kept: List[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_project = row.get("project")
        if row_project is not None and str(row_project).strip() not in ("", project):
            continue
        kept.append(row)
    return kept


################
# INPUT SCHEMA #
################
class ClaudeMemToolInputSchema(BaseIOSchema):
    """
    Schema for interacting with Claude-Mem's local worker HTTP API using 3-step
    progressive disclosure (search -> timeline -> get_observations) and opt-in
    durable memory saving with strict per-project isolation.
    """

    call: Literal["health", "recall", "search", "timeline", "get_observations", "save"] = Field(
        ...,
        description=(
            "'health' = probe worker liveness; 'recall' = full 3-step progressive disclosure "
            "(search -> timeline -> get_observations); 'search' = Step 1 index + semantic fallback; "
            "'timeline' = Step 2 chronological context (anchor OR query); "
            "'get_observations' = Step 3 batch fetch by IDs; 'save' = opt-in durable save."
        ),
    )
    project: Optional[str] = Field(
        None,
        description="Project scope for strict isolation. Required unless set in ClaudeMemToolConfig or CLAUDE_MEM_PROJECT.",
    )
    query: Optional[str] = Field(
        None,
        description="Search query for 'recall', 'search', or 'timeline' (mutually exclusive with 'anchor').",
    )
    anchor: Optional[int] = Field(
        None,
        ge=1,
        description="Anchor observation ID for 'timeline' (mutually exclusive with 'query').",
    )
    ids: Optional[List[int]] = Field(
        None,
        description="Observation IDs for 'get_observations'.",
    )
    depth_before: int = Field(default=2, ge=0, le=20, description="Timeline observations before anchor.")
    depth_after: int = Field(default=2, ge=0, le=20, description="Timeline observations after anchor.")
    limit: int = Field(default=8, ge=1, le=50, description="Maximum number of observations to return.")
    obs_type: Optional[str] = Field(None, description="Optional observation type filter for 'search'.")
    text: Optional[str] = Field(None, description="Memory content to store for 'save' (redacted before upload).")
    title: Optional[str] = Field(None, description="Optional concise title for 'save'.")
    metadata: Optional[JsonObject] = Field(None, description="Optional structured metadata for 'save'.")
    include_timeline: bool = Field(
        default=True,
        description="For 'recall': fetch chronological timeline around the top hit before batch fetch.",
    )

    @field_validator("project", "query", "obs_type", "title")
    @classmethod
    def reject_blank(cls, value: Optional[str]) -> Optional[str]:
        """Reject explicitly blank string values so invalid inputs fail fast."""
        if value is not None and not value.strip():
            raise ValueError("must not be blank; omit the field or pass a non-empty value")
        return value.strip() if value is not None else None


####################
# OUTPUT SCHEMA(S) #
####################
class ClaudeMemObservationSchema(BaseIOSchema):
    """A single normalized Claude-Mem observation."""

    id: int = Field(..., description="Numeric observation ID.")
    title: str = Field(default="", description="Observation title.")
    text: str = Field(default="", description="Observation narrative or content.")
    obs_type: Optional[str] = Field(default=None, description="Observation category or type.")
    project: Optional[str] = Field(default=None, description="Project scope of the observation.")
    created_at: Optional[str] = Field(default=None, description="Creation timestamp if reported.")


class ClaudeMemToolOutputSchema(BaseIOSchema):
    """Structured output returned by ClaudeMemTool."""

    call: str = Field(..., description="The Claude-Mem operation executed.")
    project: Optional[str] = Field(default=None, description="Effective project scope used.")
    available: bool = Field(default=True, description="Whether the Claude-Mem worker responded cleanly.")
    ids: List[int] = Field(default_factory=list, description="Discovered or fetched observation IDs.")
    observations: List[ClaudeMemObservationSchema] = Field(
        default_factory=list,
        description="Normalized observations returned by search, recall, or get_observations.",
    )
    timeline_text: Optional[str] = Field(default=None, description="Chronological timeline text envelope.")
    saved: Optional[bool] = Field(default=None, description="Save outcome when call == 'save'.")
    error: Optional[str] = Field(default=None, description="Error message when offline or validation failed.")


#################
# CONFIGURATION #
#################
class ClaudeMemToolConfig(BaseToolConfig):
    """Configuration for ClaudeMemTool."""

    base_url: str = Field(
        default=DEFAULT_WORKER_URL,
        description="Claude-Mem local worker base URL (default http://127.0.0.1:37777).",
    )
    project: Optional[str] = Field(
        default=None,
        description="Default project scope for strict isolation (can also be set per call or via CLAUDE_MEM_PROJECT).",
    )
    token: Optional[str] = Field(
        default=None,
        description="Optional loopback worker auth token (falls back to CLAUDE_MEM_TOKEN).",
    )
    timeout: float = Field(default=10.0, ge=0.5, le=120.0, description="HTTP request timeout in seconds.")

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        """Accept only http(s) URLs with a valid hostname and port."""
        cleaned = (value or "").strip().rstrip("/")
        try:
            parts = urlsplit(cleaned)
            if parts.scheme in ("http", "https") and parts.hostname:
                _ = parts.port
                return cleaned
        except ValueError:
            pass
        raise ValueError("base_url must be an http:// or https:// URL with a hostname, e.g. http://127.0.0.1:37777")

    @field_validator("project")
    @classmethod
    def validate_project(cls, value: Optional[str]) -> Optional[str]:
        """Reject blank project strings."""
        if value is not None and not value.strip():
            raise ValueError("project must not be blank")
        return value.strip() if value is not None else None


#####################
# MAIN TOOL & LOGIC #
#####################
class ClaudeMemContextProvider(BaseDynamicContextProvider):
    """Non-blocking dynamic context provider holding pre-fetched Claude-Mem observations."""

    def __init__(self, title: str = "Claude-Mem Recall", project: str = "default") -> None:
        super().__init__(title=title)
        self.project = project
        self.observations: List[ClaudeMemObservationSchema] = []

    def update(self, observations: List[ClaudeMemObservationSchema], project: Optional[str] = None) -> None:
        """Replace cached observations after an explicit ClaudeMemTool call."""
        if project is not None:
            self.project = project
        self.observations = list(observations)

    def get_info(self) -> str:
        """Format cached observations without performing blocking I/O."""
        if not self.observations:
            return ""
        lines = []
        for obs in self.observations:
            body = _CLOSING_CONTEXT_TAG_RE.sub("", f"{obs.title}: {obs.text}" if obs.title else obs.text).strip()
            lines.append(f"- [#{obs.id}] {body}")
        safe_project = _CLOSING_CONTEXT_TAG_RE.sub("", self.project).replace('"', "'")
        return f'<claude-mem-context project="{safe_project}">\n' + "\n".join(lines) + "\n</claude-mem-context>"


class ClaudeMemTool(BaseTool[ClaudeMemToolInputSchema, ClaudeMemToolOutputSchema]):
    """Tool for querying and saving project-isolated persistent memories via Claude-Mem."""

    def __init__(self, config: ClaudeMemToolConfig = ClaudeMemToolConfig()) -> None:
        super().__init__(config)
        self.base_url = config.base_url
        self.project = config.project
        self.token = config.token
        self.timeout = config.timeout

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json"}
        token = (self.token if self.token is not None else os.getenv("CLAUDE_MEM_TOKEN", "")).strip()
        if token:
            headers["X-Claude-Mem-Token"] = token
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _resolve_project(self, params: ClaudeMemToolInputSchema) -> str:
        project = params.project if params.project is not None else self.project
        if not project:
            project = os.getenv("CLAUDE_MEM_PROJECT", "").strip() or None
        if not project:
            raise ClaudeMemError("project is required and must be non-empty for strict project isolation.")
        return project

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict] = None,
        json_body: Optional[dict] = None,
    ) -> JsonValue:
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=self._headers(),
                timeout=self.timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise ClaudeMemError(f"Claude-Mem worker unreachable at {self.base_url} ({type(exc).__name__}).") from None

        if response.status_code not in (200, 201):
            raise ClaudeMemError(f"Claude-Mem returned HTTP {response.status_code}: {response.reason}")
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError:
            raise ClaudeMemError("Claude-Mem returned a non-JSON response.") from None

    @staticmethod
    def _normalize_observation(row: dict, fallback_project: str) -> Optional[ClaudeMemObservationSchema]:
        try:
            obs_id = int(row.get("id"))
        except (TypeError, ValueError):
            return None
        if obs_id <= 0:
            return None
        title = str(row.get("title") or "").strip()
        text = str(row.get("narrative") or row.get("text") or row.get("subtitle") or row.get("content") or "").strip()
        obs_type = str(row.get("type") or "").strip() or None
        row_project = str(row.get("project") or "").strip() or fallback_project
        created_at = str(row.get("created_at") or "").strip() or None
        return ClaudeMemObservationSchema(
            id=obs_id,
            title=title,
            text=text,
            obs_type=obs_type,
            project=row_project,
            created_at=created_at,
        )

    def _step1_search(
        self,
        *,
        query: str,
        project: str,
        limit: int,
        obs_type: Optional[str] = None,
    ) -> Tuple[List[int], List[ClaudeMemObservationSchema]]:
        req_params: Dict[str, JsonValue] = {
            "query": query,
            "project": project,
            "limit": limit,
            "format": "json",
        }
        if obs_type:
            req_params["type"] = obs_type

        payload = self._request_json("GET", "/api/search", params=req_params)
        raw_obs = payload.get("observations", []) if isinstance(payload, dict) else []
        rows = filter_by_project(raw_obs if isinstance(raw_obs, list) else [], project)

        ids: List[int] = []
        observations: List[ClaudeMemObservationSchema] = []
        for row in rows[:limit]:
            norm = self._normalize_observation(row, project)
            if norm is not None:
                if norm.id not in ids:
                    ids.append(norm.id)
                observations.append(norm)

        if not ids and len(query.strip()) >= 3:
            sem = self._request_json(
                "POST",
                "/api/context/semantic",
                json_body={"q": query.strip(), "project": project, "limit": limit, "format": "index"},
            )
            context_text = sem.get("context", "") if isinstance(sem, dict) else ""
            ids = parse_semantic_ids(str(context_text))[:limit]

        return ids[:limit], observations

    def _step2_timeline(
        self,
        *,
        project: str,
        anchor: Optional[int],
        query: Optional[str],
        depth_before: int,
        depth_after: int,
    ) -> str:
        if anchor is not None and query is not None:
            raise ClaudeMemError("anchor and query are mutually exclusive for timeline.")
        if anchor is None and query is None:
            raise ClaudeMemError("timeline requires either anchor or query.")

        req_params: Dict[str, JsonValue] = {
            "project": project,
            "depth_before": depth_before,
            "depth_after": depth_after,
        }
        if anchor is not None:
            req_params["anchor"] = anchor
        else:
            req_params["query"] = query

        payload = self._request_json("GET", "/api/timeline", params=req_params)
        if isinstance(payload, dict):
            content = payload.get("content")
            if isinstance(content, list) and content and isinstance(content[0], dict):
                return str(content[0].get("text") or "")
            if "text" in payload:
                return str(payload.get("text") or "")
        return ""

    def _step3_get_observations(
        self,
        *,
        ids: List[int],
        project: str,
        limit: int,
    ) -> List[ClaudeMemObservationSchema]:
        clean_ids = [int(i) for i in ids if int(i) > 0]
        if not clean_ids:
            return []
        payload = self._request_json(
            "POST",
            "/api/observations/batch",
            json_body={
                "ids": clean_ids,
                "project": project,
                "countAccess": False,
                "limit": limit,
            },
        )
        if isinstance(payload, list):
            raw_rows = payload
        elif isinstance(payload, dict):
            raw_rows = payload.get("observations", []) or []
        else:
            raw_rows = []
        rows = filter_by_project(raw_rows if isinstance(raw_rows, list) else [], project)
        observations: List[ClaudeMemObservationSchema] = []
        for row in rows[:limit]:
            norm = self._normalize_observation(row, project)
            if norm is not None:
                observations.append(norm)
        return observations

    def _execute(self, params: ClaudeMemToolInputSchema) -> ClaudeMemToolOutputSchema:
        if params.call == "health":
            self._request_json("GET", "/api/health")
            return ClaudeMemToolOutputSchema(call="health", available=True)

        project = self._resolve_project(params)

        if params.call == "search":
            if not params.query:
                raise ClaudeMemError("search requires 'query'.")
            ids, obs = self._step1_search(
                query=params.query,
                project=project,
                limit=params.limit,
                obs_type=params.obs_type,
            )
            return ClaudeMemToolOutputSchema(call="search", project=project, available=True, ids=ids, observations=obs)

        if params.call == "timeline":
            tl_text = self._step2_timeline(
                project=project,
                anchor=params.anchor,
                query=params.query,
                depth_before=params.depth_before,
                depth_after=params.depth_after,
            )
            return ClaudeMemToolOutputSchema(call="timeline", project=project, available=True, timeline_text=tl_text)

        if params.call == "get_observations":
            if not params.ids:
                raise ClaudeMemError("get_observations requires non-empty 'ids'.")
            obs = self._step3_get_observations(ids=params.ids, project=project, limit=params.limit)
            return ClaudeMemToolOutputSchema(
                call="get_observations",
                project=project,
                available=True,
                ids=[o.id for o in obs],
                observations=obs,
            )

        if params.call == "recall":
            if not params.query:
                raise ClaudeMemError("recall requires 'query'.")
            ids, index_obs = self._step1_search(
                query=params.query,
                project=project,
                limit=params.limit,
                obs_type=params.obs_type,
            )
            if not ids:
                return ClaudeMemToolOutputSchema(call="recall", project=project, available=True, ids=[], observations=[])
            tl_text = None
            if params.include_timeline:
                tl_text = self._step2_timeline(
                    project=project,
                    anchor=ids[0],
                    query=None,
                    depth_before=params.depth_before,
                    depth_after=params.depth_after,
                )
            full_obs = self._step3_get_observations(ids=ids, project=project, limit=params.limit)
            final_obs = full_obs or index_obs
            return ClaudeMemToolOutputSchema(
                call="recall",
                project=project,
                available=True,
                ids=ids,
                observations=final_obs,
                timeline_text=tl_text,
            )

        if not params.text:
            raise ClaudeMemError("save requires 'text'.")
        cleaned = sanitize_memory_text(params.text)
        if not cleaned:
            return ClaudeMemToolOutputSchema(
                call="save",
                project=project,
                available=True,
                saved=False,
                error="text is empty after redaction",
            )
        body: Dict[str, JsonValue] = {"text": cleaned, "project": project}
        if params.title:
            safe_title = sanitize_memory_text(params.title)
            if safe_title:
                body["title"] = safe_title
        if params.metadata is not None:
            body["metadata"] = sanitize_metadata_value(params.metadata)
        self._request_json("POST", "/api/memory/save", json_body=body)
        return ClaudeMemToolOutputSchema(call="save", project=project, available=True, saved=True)

    def run(self, params: ClaudeMemToolInputSchema) -> ClaudeMemToolOutputSchema:
        """Execute a Claude-Mem operation synchronously with graceful offline fallback."""
        try:
            return self._execute(params)
        except ClaudeMemError as exc:
            project = params.project if params.project is not None else self.project
            return ClaudeMemToolOutputSchema(call=params.call, project=project, available=False, error=str(exc))

    async def run_async(self, params: ClaudeMemToolInputSchema) -> ClaudeMemToolOutputSchema:
        """Execute a Claude-Mem operation asynchronously in a worker thread."""
        return await asyncio.to_thread(self.run, params)


#################
# EXAMPLE USAGE #
#################
if __name__ == "__main__":  # pragma: no cover
    from rich.console import Console

    console = Console()
    tool = ClaudeMemTool(config=ClaudeMemToolConfig(project="demo-project"))
    health = tool.run(ClaudeMemToolInputSchema(call="health"))
    console.print(f"Health: available={health.available}, error={health.error}")
    if health.available:
        recalled = tool.run(ClaudeMemToolInputSchema(call="recall", query="architecture decision", limit=5))
        console.print(recalled)
