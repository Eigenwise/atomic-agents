# Changelog

What changed in each released version of `atomic-agents`, newest first. What can break your code stands first.

Atomic Forge tools aren't part of the package. You copy them into your project, so a change to one reaches you when you update your copy.

## Unreleased

Read before upgrading:

- MCP: a server that's down, refuses the login or stops raises an `MCPConnectionError` that says so, a `RuntimeError`. A web
  server over HTTP stream used to raise an `ExceptionGroup`, so an `except*` no longer catches it. The MCP package's own
  error isn't attached any more, because it can hold your key. Calling a tool still raises a `RuntimeError`, with the new
  error as its cause.
- Do your own tests replace `ClientSession` or a transport inside `mcp_factory` or `mcp_definition_service`? Replace them in
  `mcp_session`, every connection opens there now.
- The lowest `mcp` goes from 1.8 to 1.11. `httpx` and `anyio`, which came along with it, are direct dependencies now.
- An agent without schemas, `AtomicAgent(config)`, still runs on the chat schemas and warns, with the line to write. It becomes
  an error in 3.0.
- One text for `background`, `steps` or `output_instructions` is used as one line, with a warning. It used to be split into
  its letters. A text becomes an error in 3.0.

New:

- `MCPConnection`: the address or the command of an MCP server together with its headers, environment and time limit, for a
  server that wants a key. Pass it to `fetch_mcp_tools` and its siblings in place of the address.
- Errors say what to do: a client that Instructor hasn't wrapped names the function that wraps it, and a schema without a
  docstring shows the lines to write. A run that the provider refused has a note with the agent and the model, and one whose
  answer never fit the schema usually has a note with the fields that were wrong.

## 2.18.1 (2027-01-02)

Read before upgrading:

- A message that doesn't fit `max_context_tokens` leaves the history again after the error, so your next message no longer
  pushes out the earlier turns. Did your code catch that error, trim the history and go on? Then pass the message again. Did it
  delete that message itself? Drop that part, it would now delete the turn before it. (#612)

Forge tools:

- `weather`: "America" no longer counts as the United States. "Lima, America" gave the weather of Lima in Ohio, now the tool
  says it can't find the place. "Boston, America" isn't found any more either, "Boston, USA" is. (#613)

Examples and docs:

- The README, docs, examples and docstrings name the providers' current models: `gpt-6-luna` and `gpt-6.2-sol` at OpenAI, `gemma4` at Ollama, and `MiniMax-M4` beside `MiniMax-M3.1-Flash`. Your code behaves as before: an agent that leaves `model` out still runs on `gpt-5.6-terra`. (#610)

## 2.18.0 (2027-01-01)

Read before upgrading:

- `AtomicToolManager.read_tool_config` and `AtomicToolManager.load_env_file` are gone from `atomic_assembler`. Nothing in the package called them. For your own code there are `yaml.safe_load` and `dotenv_values` from `python-dotenv`.
- `pyyaml` is no longer a direct dependency. LiteLLM still pulls it in today, so if your code imports `yaml`, list `pyyaml` in your own dependencies.
- `format_tool_message` is deprecated and will be removed in 3.0. Calling it raises a `DeprecationWarning`. Build the tool call dict yourself, with `tool_call.model_dump_json()` as its arguments.
- The demos at the bottom of `atomic_agent.py` and `chat_history.py` are gone, so running those modules with `python -m` does nothing.
- `run()` and its three siblings check their input before anything is sent. A dict that fits the input schema reaches the model
  whole now, where the model used to get `{}`. A string or a list raises a `TypeError` that says what to pass, it used to be a
  `ValidationError` about a message. (#594, #605)
- A dict that doesn't fit the input schema still runs, and the model still gets `{}`. So does an instance of another schema
  than the declared one, and something empty like `""` or `{}`, which counts as no input. All three give a `FutureWarning` and
  become errors in 3.0. (#594, #605)
- The package tells type checkers that it has types (`py.typed`), so mypy reads them and can report mistakes it couldn't see
  before. (#595)
- A config warns about an option it doesn't know and names the one it looks like. `AgentConfig(modell=...)` used to run the
  default model without a word. `AgentConfig` also warns when no `model` is named. What gets sent stays the same, and both
  become errors in 3.0. (#596)
- A `run_async` that is cancelled, by a timeout for example, takes its user message out of the history again, and so does a run
  stopped with Ctrl+C. A retry used to send the same message twice. If you removed that message yourself, drop that code: it
  would now delete the turn before it. (#565)
- A system prompt generator copies the dict of context providers you give it, so a provider registered on one agent no longer
  shows up in another. Adding one to your own dict afterwards used to change the prompt. Use
  `agent.register_context_provider` for that. (#575)
- An MCP tool leaves out a `null` in a nested, optional field when the server's schema doesn't allow one there. Models write
  it for a field they don't use. If your server does take that `null`, let its schema say so, with
  `"type": ["string", "null"]` for example.
- The source archive on PyPI holds only the two packages and the files needed to build them. Tests, examples, docs and Forge tools are in the Git repository.

New:

- `AgentConfig(context_placement="newest_message")` sends the context providers' text with the newest user message instead of
  in the system prompt. In a long chat with context that changes every turn, OpenAI, Claude and Gemini can then read most of
  the chat from their cache, which is a lot cheaper. The default stays the system prompt. (#607)
- A tool, resource, prompt, agent or decision has its `input_schema` and `output_schema` on the class too, so
  `AtomicAgent[Question, SearchTool.input_schema]` works without making the tool first. (#595)
- Tested on Python 3.14, on Linux and Windows. (#599)
- `agent.run(..., history=ChatHistory())`, in all four run methods: a run with a history of its own, which leaves the agent's
  as it was. With one each, many runs can go at the same time on one agent. (#597)

Fixes:

- An agent or decision run with the wrong kind of client says which method to use, under `python -O` too. (#594)
- When `max_context_tokens` can't fit the new input, the run still raises `ValueError`, and the history now stays as it was. Older turns used to be deleted first. (#552)
- Streamed responses and history snapshots keep field names when they're validated again, so serialization aliases don't break them. (#570)
- MCP: tuple schemas written the draft-07 way, with `items` as a list, generate a working model. (#527, #577)
- MCP: the model sees the fields of an object that a tool describes in place, or behind a single `allOf`. It used to hear only
  that it's an object, and behind an `allOf` nothing at all. You still get a dictionary, and the server still checks what's in
  it. (#340, #551, #558, #578)
- MCP: backslashes in STDIO commands are kept on Windows. (#562)
- MCP: the query parameters of a resource template, as in FastMCP's `{?query,limit}`, are separate optional parameters. They used to be one required parameter whose value ended up in the path. (#603)
- The `atomic` command deletes its temporary clone on Windows. (#553)
- The tool list in the `atomic` command takes the keyboard as soon as it has loaded. (#589)

Forge tools:

- New: `keenable_search` (#548) and `serpapi_search` (#571).
- `keenable_search` no longer follows redirects, so your API key can't end up at another host. (#576)
- `arxiv_search`, `bocha_search`, `serply_search` and `wikipedia_search` report failed queries in a `failures` list. A failed query used to look like a search with no matches. (#555, #563, #557, #538)
- `arxiv_search`: a search sorted by date requires every keyword. (#568, #580)
- `datetime_tool`: an offset without a clock time is rejected, and dates at the edge of the supported range no longer overflow. (#531, #550)
- The YouTube tools send the API key in a header, so it no longer shows up in error messages. (#586)
- `youtube_transcript_scraper`: with no language given, it takes English captions, including regional ones, and otherwise the spoken language. (#567, #579)
- `weather`: cities written with "UK", "USA" or "Washington, DC" are found. (#569)
- `webpage_scraper`: a container with less than a quarter of the page's text, such as a menu, a skip link or a table of
  contents, is no longer taken for the article. A `<main>` with text always is. If nothing fits, you get the whole page. (#543)
- `calculator`: `gcd` and `lcm` count every number you give them, not only the first two. (#564)
- The second Tavily tool in `atomic-forge/atomic_tools` is gone. Use `atomic-forge/tools/tavily_search`.

Examples and docs:

- The README and guide examples run again, and the guides no longer use `gpt-4o` or `gpt-4o-mini`. (#581, #586)
- New page: [which Instructor mode each model takes](https://eigenwise.github.io/atomic-agents/guides/models-and-modes.html). The OpenAI and
  Claude examples ask with `Mode.JSON_SCHEMA`, which the newest models want. (#591)
- The error guide shows how to catch the errors that really come: one `InstructorRetryException`, with the cause inside it. (#592)
- The streaming examples print each answer once, and no page or example names a model its provider has stopped. (#593)
- Every example reads its key from a `.env` file in its own folder, so it runs with the command in its README. (#598)
- The texts for AI assistants (`llms.txt` and its siblings) come out of the docs by themselves, with every page in them. (#601)
- The observability guide shows how to send traces to LangWatch. (#584)
- The calculators in the orchestration and Phoenix examples no longer run the model's text as Python. (#581)

## 2.17.0 (2026-12-22)

Read before upgrading:

- Needs Instructor 1.18 or newer. (#542)
- `Mode.JSON_SCHEMA` on OpenAI is strict: optional fields become required and a free `dict[str, str]` raises. `model_api_parameters={"strict": False}` gives the earlier format back. (#542)
- `instructor[anthropic]` now installs anthropic 2.3.0, which refuses `httpx` clients. This matters if you pass your own HTTP client. (#542)
- MCP: a nested object behind a `$ref` keeps keys its schema doesn't declare, unless it says `additionalProperties: false`. (#523)
- An agent without a `model` now also sends `reasoning_effort="none"` on an OpenAI client in TOOLS mode. If you name `gpt-5.6-terra` yourself, add it to `model_api_parameters`. (#545)

Also:

- New: `AtomicDecision` for decision models, which returns your schema and a probability per answer. (#544)
- Type checkers accept an async client in `AgentConfig` again. (#546)
- `youtube_transcript_scraper` accepts more kinds of YouTube links. (#521)

## 2.16.3 (2026-12-20)

Read before upgrading:

- A run that fails or is cut short no longer leaves its user message in history. (#481, #508)
- MCP: values in properties that a schema allows through `additionalProperties` are kept. (#389)
- MCP: a sync call on a persistent session without a usable event loop raises a `RuntimeError` with a new message. (#387)
- `outcrawl_search` raises when every query fails. (#494)
- `datetime_tool`: `shift` applies hours, minutes and seconds as elapsed time across daylight saving changes. (#353)

Also:

- Fixes for generic tool subclasses, recursive and oddly named MCP properties, nested schema classes in saved history, and `ChatHistory(max_messages=0)`.
- New Forge tool `datacircle`, and fixes in several other Forge tools.

## 2.16.2 (2026-11-17)

Read before upgrading:

- `AgentConfig.max_context_tokens` has to be a positive number or `None`. (#475)
- `TokenCounter.count_text()` counts the text alone, so results are a few tokens lower. (#407)
- MCP: a server argument named `tool_name`, `resource_name` or `prompt_name` now appears as `mcp_tool_name`, `mcp_resource_name` or `mcp_prompt_name` on the input model. (#409)
- MCP: fixed-length tuples are checked per position, and `minProperties` and `maxProperties` are enforced. (#391, #463)
- Tracing: Anthropic input token totals now include cache reads and writes. (#404)
- `ChatHistory.dump()` no longer stores computed fields. (#388)

Also:

- Fixes for loading saved history, generic schemas, streamed JSON that starts with whitespace, MCP discovery and many Forge tools and examples.

## 2.16.1 (2026-11-17)

Read before upgrading:

- Fixes a privacy leak. In 2.15.0 and 2.16.0, with `hide_inputs` on and `hide_outputs` off, a failed call could write input values to a trace in the exception message. Upgrade, and treat exception events recorded by those versions as possibly containing inputs. (#403)

## 2.16.0 (2026-11-14)

Read before upgrading:

- `AgentConfig.model` defaults to `gpt-5.6-terra`. Set `model` to stay on another one. (#355)
- `AgentConfig` takes its `mode` from the Instructor client and warns when yours disagrees. (#293)
- `ChatHistory(max_messages=...)` only accepts a non-negative `int` or `None`. (#356)
- Media on fields declared with `exclude=True` is no longer sent to the model. (#359)
- MCP: endpoint URLs keep their query string, and a path that ends in `/mcp` or `/sse` is used as given. (#364)
- MCP: generated models enforce the schema's bounds, lengths, patterns and item counts. (#363)
- MCP: resource URIs are kept exactly as the server sent them. (#345)
- `token:counted` handlers stay on the agent that registered them. (#347)

Also:

- Opt-in capture of chat messages in traces. (#334)
- New Forge tools `deed_page`, `sofya_search` and `outcrawl_search`. The calculator honors `safe_mode`. (#330, #367, #339, #361)
- Many fixes in generic agents, hooks, MCP, tracing, Forge tools and the `atomic` command.

## 2.15.0 (2026-10-21)

Read before upgrading:

- `atomic-agents[observability]` installs only `opentelemetry-api`. Phoenix users switch to `atomic-agents[phoenix]`.

Also:

- Tracing emits OpenTelemetry GenAI spans, with one span per model attempt and token usage, so any OTLP backend can read them.
- `AgentConfig(name=...)`, `using_conversation(...)` and `TracingConfig` for what is hidden or cut off.

## 2.14.0 (2026-10-20)

- Tracing can be switched on with the standard `opentelemetry-instrument` launcher.
- Manual setup and auto-discovery no longer create duplicate spans.

## 2.13.1 (2026-10-19)

- Pyright and Pylance treat `model_api_parameters` and `max_context_tokens` as optional again.

## 2.13.0 (2026-10-19)

Read before upgrading:

- Needs Instructor 1.17 or newer, Pydantic 2.11.4 and MCP 1.8.0. The exact Instructor pin is gone. (#310)
- Instructor 1.17 counts `max_retries` differently: 3 now means the first attempt plus three retries.

Also:

- A caller's `strict` setting is kept while streaming.

## 2.12.1 (2026-10-19)

Read before upgrading:

- Needs `mcp` below 2.0, so a fresh install can import the MCP connector. (#308)
- Tools, resources and prompts no longer share one default configuration. (#307)

Also:

- Fixes for tool argument serialization, streaming with field aliases and dictionary arguments in MCP tools. (#312, #314, #313)

## 2.12.0 (2026-10-15)

Read before upgrading:

- MCP: an error result from a server raises a `RuntimeError`.
- The YouTube transcript tool needs `youtube-transcript-api` 1.x. Update your copy.

Also:

- MCP discovery reads every page, and schema references to non-object definitions resolve.
- The incoming message counts toward the context token budget.
- Loading invalid serialized data keeps the chat history.

## 2.11.0 (2026-10-15)

Read before upgrading:

- If you already use Phoenix's `register(auto_instrument=True)`, agent and tool payloads are exported after this upgrade. Set `OPENINFERENCE_HIDE_INPUTS` and `OPENINFERENCE_HIDE_OUTPUTS` to redact them.

Also:

- Optional Arize Phoenix / OpenInference tracing for agents and tools, with a `phoenix-tracing` example.

## 2.10.3 (2026-09-27)

- `ChatHistory.copy()` works with schemas defined inside a function. (#288)
- MCP tools with nullable fields no longer disappear from discovery. (#283)
- New Forge tool `serply_search`. (#284)

## 2.10.2 (2026-08-24)

- MCP resource discovery always lists resource templates. (#280)

## 2.10.1 (2026-08-20)

- `TokenCounter.count_context()` no longer counts request overhead twice. (#279)

## 2.10.0 (2026-08-11)

- New `VideoURL` type for providers that accept video input.

## 2.9.1 (2026-07-13)

- `SystemPromptGenerator` no longer changes the `output_instructions` list you pass in.

## 2.9.0 (2026-07-09)

- New `BaseChatHistory` base class, so you can plug in your own memory backend. `ChatHistory` works as before.

## 2.8.1 (2026-06-09)

- The project moved to `github.com/eigenwise`.
- MiniMax M3 is the default MiniMax model. (#257)

## 2.8.0 (2026-05-29)

- New `BaseSystemPromptGenerator` base class for custom system prompts.
- New `max_context_tokens` to trim history automatically.
- Fixed a `TypeError` on `None` in MCP prompt text. (#252)
- New Forge tools: `arxiv_search`, `datetime_tool`, `hackernews_search`, `pdf_reader`, `weather`, `wikipedia_search` and `fia_signals`.

## 2.7.5 (2026-03-31)

- Instructor 1.14.5. Provider SDKs install through Instructor extras, such as `instructor[anthropic]`. (#225, #226)

## 2.7.4 (2026-03-23)

- Fixed enum output validation, the type of the turn ID in delete, and empty streamed responses. (#218, #212, #214)

## 2.7.3 (2026-03-17)

- The context window size is read from the model's input limit. It used the output limit before. (#216)

## 2.7.1 (2026-02-14)

- Images, PDFs and audio work when nested inside sub-schemas. (#208)
- New `bocha_search` Forge tool and `nested-multimodal` example.

## 2.6.0 (2026-01-03)

Read before upgrading:

- MCP: `structuredContent` of an unexpected type raises `TypeError`.

Also:

- MCP tools with an `outputSchema` get a typed output model.

## 2.5.0 (2025-12-23)

- Token counting across providers, with LiteLLM as a new dependency. (#197)
- Claude Code plugin and a memory guide. (#199, #200)

## 2.4.1 (2025-12-12)

- Python version classifiers added to the package metadata.

## 2.4.0 (2025-12-12)

- `agent.messages` is up to date after `run()` completes. (#195)

## 2.3.0 (2025-11-30)

Read before upgrading:

- Instructor is pinned to 1.13.0.

Also:

- Configurable `assistant_role`, for Gemini. (#188)
- FastAPI example, and the repository moved from Poetry to uv. (#189, #191)

## 2.2.2 (2025-11-20)

- Generic type parameters are kept when you subclass `AtomicAgent`. (#187)

## 2.2.1 (2025-10-24)

- Fixed Pydantic 2.11 deprecation warnings. (#183)

## 2.2.0 (2025-09-20)

- MCP resources and prompts. (#177)

## 2.1.0 (2025-08-31)

Read before upgrading:

- Instructor is pinned to 1.9.2. (#176)

Also:

- Instructor hooks on agents. (#175)

## 2.0.5 (2025-08-24)

- Schema properties return your own types, where they returned `BaseIOSchema`. (#172)
- The single `llms.txt` is split into several files. (#169)

## 2.0.4 (2025-08-21)

- Fixed output schema validation on repeated runs. (#168)
- Qdrant example. (#167)

## 2.0.3 (2025-08-16)

- Fixed MCP input schemas. (#165)

## 2.0.2 (2025-08-13)

Read before upgrading:

- Needs Textual 5.3 or newer.

## 2.0.1 (2025-08-01)

Read before upgrading:

- The module `base_agent.py` is renamed to `atomic_agent.py`. (#159)

## 2.0.0 (2025-07-31)

Read before upgrading, with the [upgrade guide](https://github.com/eigenwise/atomic-agents/blob/main/UPGRADE_DOC.md):

- Needs Python 3.12 or newer.
- `.lib` is gone from all import paths.
- Renamed: `BaseAgent` to `AtomicAgent`, `BaseAgentConfig` to `AgentConfig`, `AgentMemory` to `ChatHistory`, `SystemPromptContextProviderBase` to `BaseDynamicContextProvider`, and the basic input and output schemas.
- Schemas of agents and tools are type parameters, such as `BaseTool[Input, Output]`.
- Provider parameters such as `temperature` go in `model_api_parameters`.
- `run_async` returns the complete response. Use `run_async_stream` to stream.
- MCP connects over Streamable HTTP by default. Pass the SSE transport for servers that only speak SSE.

## 1.1.11 (2025-07-09)

- Fixed duplicated memory when processing list fields. (#148)

## 1.1.10 (2025-07-08)

- Instructor version bump.

## 1.1.9 (2025-07-08)

Read before upgrading:

- Needs Instructor 1.9.0 or newer.

## 1.1.7 (2025-07-08)

- Fixes in `AgentMemory`. (#147)

## 1.1.6 (2025-07-08)

- No notes. The only commit found is the version bump.

## 1.1.5 (2025-07-05)

- No notes. The only commit found is the version bump.

## 1.1.4 (2025-06-26)

- Better handling of multimodal content in `AgentMemory`, and a type hint fix in `BaseTool.run()`. (#137, #136)

## 1.1.3 (2025-05-22)

Read before upgrading:

- Needs Pydantic 2.11 or newer.

Also:

- The webpage scraper tool has an `error` field. Fixed MCP schema models with newer Pydantic. (#124, #128)

## 1.1.2 (2025-05-11)

- The exact Pydantic pin is loosened to 2.10.3 or newer. OpenRouter example and doc fixes. (#114, #117, #120, #121)

## 1.1.1 (2025-05-11)

- No notes or version commit found.

## 1.1.0 (2025-04-21)

Read before upgrading:

- Needs Python 3.10 or newer, and pins Pydantic to 2.10.3.

Also:

- MCP support with a helper factory and an example. (#111)

## 1.0.26 (2025-04-04)

- `run_async()` sends the system role too. The Ollama example uses JSON mode. (#101, #103)

## 1.0.25 (2025-03-28)

- New `system_role` in `BaseAgentConfig`. (#99)

## 1.0.24 (2025-03-20)

- Small fix for `o3-mini`. Its GitHub release is tagged `v1.0.23`. (#95)

## 1.0.23 (2025-02-25)

- License specification updated in the package metadata.

## 1.0.22 (2025-02-25)

- Fixed serialization of message content in history. (#90)

## 1.0.21 (2025-02-21)

- Documentation updates.

## 1.0.20 (2025-02-20)

- You can pass any parameter on to the model API. (#86)

## 1.0.19 (2025-02-03)

- Undoes changes to async and streaming.

## 1.0.18 (2025-02-03)

- Tavily search tool, arbitrary image keys for multimodal input, and a fix for `run_async`'s response stream. (#61, #74, #68)

## 1.0.17 (2025-01-09)

Read before upgrading:

- `python-dotenv` is no longer a core dependency. (#55)

## 1.0.16 (2024-12-28)

- Multimodal input: use `instructor.Image` in a schema.

## 1.0.15 (2024-11-18)

- Dependency alignment.

## 1.0.14 (2024-11-18)

- Dependency version ranges updated.

## 1.0.12 (2024-11-16)

- Typing fix in the base agent. (#38)

## 1.0.11 (2024-11-15)

Read before upgrading:

- `stream_response_async` is deprecated. Use `run_async`. (#35)

## 1.0.10 (2024-11-12)

- Maximum token setting. (#29)
- Python 3.9 is allowed.

## 1.0.9 (2024-11-06)

- Async and streaming responses on the base agent, a temperature setting, and deleting by turn ID. (#27, #24, #23)

## 1.0.8 (2024-10-17)

Read before upgrading:

- `ToolInterfaceAgent` is removed, and `AgentMemory` is reworked.
- Needs Python 3.11 or newer.

Also:

- The official 1.x release, with a SearXNG search tool and new examples.

## 1.0.7 (2024-10-11)

- No notes. The version commit changes test setup and lockfiles.

## 1.0.6 (2024-10-10)

- No notes. The version commit is formatting.

## 1.0.5 (2024-10-04)

- No notes. The version commit restructures the repository and the build setup.

## 1.0.4 (2024-10-04)

- No notes or version commit found.

## 1.0.3 (2024-10-04)

- No notes or version commit found.

## 1.0.2 (2024-10-04)

- No notes or version commit found.

## 1.0.0 (2024-10-03)

Read before upgrading:

- The repository became a monorepo. Tools moved out of the library, and some old tools were removed.

## 0.3.7 (2024-09-12)

- Version bump and dependency tidying.

## 0.3.6 (2024-09-12)

- Version bump. GitHub release only, not on PyPI.

## 0.3.5 (2024-09-12)

- Fixed version ranges of dependencies. Tagged only, not on PyPI.

## 0.3.4 (2024-09-12)

- Updated dependencies.

## 0.3.3 (2024-09-12)

- Fixed a Pydantic deprecation warning.

## 0.3.2 (2024-09-07)

- The chatbot example can use a local LLaMA model. The SearXNG tool became multithreaded. (#15)

## 0.3.0 (2024-08-03)

- No notes. The only change found is to examples.

## 0.2.2 (2024-08-03)

- Reworked configuration with docstrings and class names, and added turn IDs. GitHub release only, not on PyPI. (#13)

## 0.2.1 (2024-07-25)

Read before upgrading:

- `BaseAgentIO` is now `BaseIOSchema`, and `tools/base.py` is now `tools/base_tool.py`.
- Tool schemas are named `MyToolInputSchema` and `MyToolOutputSchema`.
- `SystemPromptInfo`, `ToolInputModel` and lifecycle events are removed.

## 0.2.0 (2024-07-25)

- Tagged, not published on PyPI. Its changes are listed under 0.2.1.

## 0.1.46 (2024-07-11)

Read before upgrading:

- `ChatAgent` names became `Agent`, and `ChatMemory` became `AgentMemory`. (#6, #7)

## 0.1.45 (2024-07-09)

- More consistent schema names, and a product search assistant example. (#4, #5)

## 0.1.44 (2024-06-21)

- More examples, simpler configuration, and a fix for chat memory not being copied.

## 0.1.43 (2024-06-12)

- Large configuration refactor.

## 0.1.42 (2024-06-11)

- MIT license. Configuration classes everywhere, and `include_planning_step` removed from the chat agent.

## 0.1.41 (2024-06-08)

- Tools and the system prompt generator take configuration objects.

## 0.1.40 (2024-06-06)

- Serper search tool, and a fix in the system prompt generator.

## 0.1.39 (2024-06-05)

- Tool interface agent, docstrings and first docs.

## 0.1.38 (2024-06-04)

- Release on PyPI with a simpler setup.

## 0.1.36 (2024-06-04)

- No notes. Version bump after work on the publishing workflow.

## 0.1.8 (2024-06-04)

- No notes or version commit found.

## 0.1.5 (2024-06-04)

- No notes. Version bump.

## 0.1.4 (2024-06-04)

- The commit that creates the pip package sets this version.

## 0.1.3 (2024-06-04)

- No notes or version commit found.

## 0.1.2 (2024-06-04)

- No notes or version commit found.

## 0.1.1 (2024-06-04)

- No notes or version commit found.

## 0.1 (2024-06-04)

- No notes or version commit found.
