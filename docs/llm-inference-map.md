# LLM Inference Map

> **Keep this current.** Every place the system runs a local LLM inference / analysis call
> is listed here. When you **add, move, or remove** such a call, update this map in the
> *same* change — record the **`file` + enclosing symbol**, the **input-context variable**
> (the variable that holds the prompt/text fed to the model), and the prompt/config source.
>
> **Anchoring: symbol names, never line numbers.** Rows anchor on a file and its enclosing
> function or method, because line numbers go stale with any edit above the call site. To
> locate a row: `grep -n "def <symbol>" <file>`.
>
> Local inference runs through **KB_Inference** (FastAPI over Ollama/Gemma/Qwen); Claude
> completion routes run through the CLI or Messages API clients in **KB_Core**; a route to
> `openai-compatible` runs through the two OpenAI-compatible clients there (completions
> and embeddings), against whatever endpoint the routing file names. KB_Core orchestrates
> all analysis.

## KB_Core — analysis / orchestration

The "analysis" callers. Each pass's prompt is a template in `enrichment.toml`; the engine
call is the bridge in `ingest/inference.py`.

| Call site | What it does | Input-context variable | Prompt / config source |
|---|---|---|---|
| `src/kb_core/ingest/llm.py` — `LLMEnricher.enrich` (model call via `pass_client.complete` inside its per-pass loop) | runs each configured enrichment pass over a node. Every pass is selected through `clients_by_pass`, resolved per-task from `inference.toml` (`clients_for_passes`; currently every pass routes claude-cli on Haiku: `extract_entities` and `doc_kind` on per-task `claude-haiku-5-5` overrides, the rest on the provider default). A pass with `max_content_chars` in `enrichment.toml` gets the note's head and tail instead of the whole text (`excerpt`, same file); `extract_entities` sets none. Same dispatcher, no new call site: `extract_entities` now also emits optional `occurred_at`/`role` per anchor; `discover_classes` now also emits a structural `kind` per class. The call and the check of its reply sit together inside `kb_core.reply.watch` (a pass with no shape is watched unchecked); a pass with a shape parses its reply with `kb_core.reply.parse_reply` against the pass's schema file and `TARGET_READS` (same file) before its handler writes, so a bad reply (not JSON, a key the pass reads missing, an extracted entity's or a discovered class's `name` included, a wrong JSON type, or a reply the route reports as cut off) writes nothing for that pass: `enrich` records one `reply_malformed` row (`KnowledgeBase.record_bad_reply`), applies what valid earlier passes built and raises `MalformedReply`, which the enrichment worker retries and ends as a failed pass. A note's earlier class votes and `belongs_to` links are cleared beside the first valid reply that replaces them (`KnowledgeBase.clear_class_votes`, `clear_class_links`), and until then `_class_list` leaves them out of `{entity_classes}`, so the prompt text is what it was. The `entity_gate` pass is fed every note the run was asked for except one with source `agent` (`kb_core.domain.AGENT_SOURCE`) and one under a folder excluded from analysis: for an agent's note `enrich` skips the pass, so it is in neither the report nor the providers, and clears a noise flag an earlier gate left on the note (`KnowledgeBase.set_entity_eligible`) once, before the first pass, so its entity passes run. The other four passes are fed, beside the notes a source's `FlagEnrichment` stage queues, every note with source `agent` and type `note`, which `KnowledgeBase._persist_node` (`add_memory`, the dashboard's new note) and `KnowledgeBase.update` (`update_memory`) queue in the statement that writes it, on creation or when its content hash (title and text) changes; a move or a summary, tags, uri or document-kind write alone queues nothing. Stored notes with source `agent` and type `note` are also queued by `KnowledgeBase.queue_agent_notes` when an operator runs `kb-embed-backfill --queue-agent-notes` (`queue_agent_notes` and `main` in `src/kb_core/embed_backfill.py`): every one not already waiting whose latest completion records no model call for its current text without the gate, so a note settled with no pass is fed the passes once they are on, and so is one analysed earlier and completed again on the same text with no pass. `EnrichmentWorker._process` (`src/kb_core/ingest/enrichment.py`) clears the extraction and document-kind cursors, through `reset_if_text_moved` on `KnowledgeBase.mark_enriched`, of a note with source `agent` it completes with no LLM pass at all (no LLM enricher built: `llm_passes = false`, an enrichment file with no pass, or none) when the text completed is not the one the note was last completed on, so a note analysed earlier and edited while the passes were off is fed extraction and the document kind by re-analysis once they are back | **`context`** — dict assembled at the top of `LLMEnricher.enrich`; rendered into the user prompt via `render_template(p.user, context)` | `enrichment.toml` (`[[pass]]` system + user templates, including `prompts/doc_kind.*.md` + `schemas/doc_kind.json`, `prompts/entities.system.md` + `schemas/entities.json`, `prompts/discover_classes.system.md` + `schemas/entity_classes.json`); pass routing in ingest/reanalysis daemons; prompt text resolved by PromptResolver in load_passes — overlay from policy.toml [prompts] overlay_dir (default prompts.local/), {{include:…}} partials, {{taxonomy}} from [taxonomy]; `{{pref:NAME}}` markers in a system prompt are expanded by `kb_core.preferences.expand_markers` inside `PromptResolver.load`, with the preferences `load_passes` was given (the shipped words when none) |
| `src/kb_core/analysis/reanalysis.py` — `ReanalysisWorker._process` (dispatcher call via `enricher.enrich(...)` inside its per-node loop) | re-runs the enrichers over nodes whose **inputs** moved — per-node dependency cursors, not a corpus-wide watermark. Each pass runs only when the one vocabulary it depends on changed (`extract_entities` ← active entity classes, `doc_kind` ← in-use doc kinds) or, for `entity_gate`, when its 30-day clock fires; that clock never makes a note with source `agent` due (`KnowledgeBase.due_for_reanalysis`), since the gate is never asked about one. `reanalysis_sources` in `src/kb_core/analysis/daemon.py` always includes source `agent` in what the worker selects. An agent note analysed earlier and edited while no LLM pass ran has its extraction and document-kind cursors cleared by the lane's settle (`EnrichmentWorker._process`), so it is selected here for those two passes once they run; a note of another source edited meanwhile keeps the cursors of its earlier text, as before. `only=` carries that subset into `LLMEnricher.enrich`. On `ProviderUnavailable` the node is left untouched (still due), the provider is paused and the batch stops; `run`/`run_node`/`backfill` skip while a gated provider (the recrawl passes' remote providers) is paused. A bad reply (`MalformedReply`, recorded by `LLMEnricher.enrich`) lets the remaining enrichers run, then the node is a failed re-analysis (`mark_analysis_failed` with the cursors asked for, never the gate clock of a note with source `agent`, which `_process` drops from the cursors of a manual re-crawl or backfill of one) and one line is logged without a traceback (logger `kb_core.analysis.reanalysis`, WARNING); a reply that tripped the brake (ten bad replies in a row on its route) adds the provider to the gate and stops the batch | **`context`** (`ingest/llm.py`'s `LLMEnricher.enrich`) — same dict, rebuilt inside `LLMEnricher.enrich` per node | `enrichment.toml` |
| `src/kb_core/ingest/inference.py` — `HTTPInferenceClient.complete` | one stateless turn through KB_Inference `/chat`; handles whichever tasks `inference.toml` routes local (currently none of the chat tasks: `doc_kind`, `describe_entity` and `merge_judge` moved to claude-cli; as shipped only `embed` routes to the `local` provider, through the embedding client). A server that cannot be reached at all (refused / no route / no host: the request never left) raises `ProviderUnavailable(provider="local")` with a 60 s `until` (`_transport_error`), so callers defer and pause instead of failing the node. So does an HTTP **503** (KB_Inference up, Ollama down or busy), with `until` from the response's `Retry-After` clamped to 5 s–15 min (`_retry_after`, default 60 s); timeouts, resets and every other HTTP error stay `InferenceError`. When a shape was passed and the `/chat` response says `truncated` (generation stopped at the token limit), it raises `MalformedReply.cut()` after the session purge: a reply that is not retried, since the same input is cut the same way. The reply is reported to `kb_core.llm_usage.report` with no token count (the `/chat` response carries none), before the truncation check, so a local completion is a counted call with unknown tokens; the report takes the model the client has already learned and never asks `/health` for it | **`system_prompt`, `user_prompt`** params → assembled into `body` inside `HTTPInferenceClient.complete` | caller-supplied; local chat model is whatever KB_Inference serves (`OLLAMA_MODEL`) |
| `src/kb_core/ingest/claude_cli_client.py` — `ClaudeCliInferenceClient.complete` | one stateless completion via `claude -p`; handles configured Claude enrichment/judgment work and, explicitly, concept coherence + labeling; a task's `effort` in `inference.toml` is passed as `--effort` (none sent when unset); optionally `--output-format json`, which returns the envelope's `result` and stashes the call's token usage + cost on `last_usage` for the retrieval disclosure surface (off by default). Hardened by default (`--tools ""`, empty strict MCP config, no setting sources); `hardened=False` opts out. The subprocess gets the process environment less `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` (`cli_subprocess_env`, the one rule `_subprocess_env` and the sign-in reader share); `CLAUDE_CODE_OAUTH_TOKEN` is left in place for `claude`, which is how a machine with no browser is signed in, and `--bare` is never passed. Every message built from a failed call's output (`_stream_detail`, `_failure_error`, the unparseable-envelope error) has the values of those three variables replaced by `<secret>` first (`redact_cli_secrets`), before it is cut to length or classified, so a quota or sign-in failure is still a `ProviderUnavailable`. A reply is reported to `kb_core.llm_usage.report`: in text mode with no token count, in JSON mode with the envelope's four scalar counts (`llm_usage.from_claude_envelope`). A routed client runs in JSON mode only when the routing file sets `count_tokens = true` or a `daily_tokens` ceiling in `[provider.claude-cli]` (`InferenceRouter._client`); a call that failed reports nothing | **`system_prompt`, `user_prompt`** params → `--system-prompt` + stdin; `schema` appended to system | caller-supplied; `KB_CLAUDE_CLI_MODEL` for general work, `KB_CONCEPT_LABEL_MODEL` for concepts (both default `claude-sonnet-5`) |
| `src/kb_core/ingest/anthropic_client.py` — `AnthropicInferenceClient.complete` | one stateless turn via Claude `messages.create`; optional direct-API completion route (no embeddings), same `InferenceClient.complete` contract. When a shape was passed and the response's `stop_reason` is `max_tokens`, it raises `MalformedReply.cut()` (not retried) instead of returning the incomplete JSON. The response's `usage` is reported to `kb_core.llm_usage.report` (`llm_usage.from_anthropic`) before the cut check, so a cut-off reply is counted | **`system_prompt`, `user_prompt`** params → `system=` + `messages=[{user}]`; `schema` appended to `system` | caller-supplied; `KB_ANTHROPIC_MODEL` or concept-specific model (default `claude-sonnet-5`) |
| `src/kb_core/ingest/openai_completion.py` — `OpenAICompatibleCompletionClient.complete` | one stateless turn via `POST <url>/chat/completions` on a remote OpenAI-compatible endpoint: the completion route for a task `inference.toml` sends to `openai-compatible`, same `InferenceClient.complete` contract. **Prompt and note text leave the machine when a task is routed here**; no shipped routing selects it. Constructed in one place, `build_completion_client` (`src/kb_core/inference_routing.py`), which `InferenceRouter._client` calls for this provider (every other provider still goes through `build_inference_client`, which refuses this one by name); the key is read from the environment variable `api_key` names at that moment and held nowhere else, and an unset variable is a `RoutingError` naming it. The request is `{"model", "messages": [system, user]}` and nothing else (no `response_format`, no token limit); the reply is `choices[0].message.content`, stripped. When a shape was passed and `finish_reason` is `length`, it raises `MalformedReply.cut()` (not retried). Failures map as the embedding client next door maps them, through the helpers it shares (`_post`, `_status_error` in `openai_embeddings.py`): unreachable host, HTTP 503 and 429 → `ProviderUnavailable(provider="openai-compatible")` paused for `Retry-After` (clamped, 60 s when absent); 401 and 403 → the same, paused 15 min; a timeout, any other status (a redirect included: it is never followed) and a malformed body → `InferenceError`. The provider name is shared with the embedding client, so a pause recorded for either kind holds both. The key is replaced by `<secret>` in the reply excerpt, and no error carries the request, its headers or the prompt text. One call may take `KB_INFERENCE_TIMEOUT`, else 300 s (`REMOTE_COMPLETION_TIMEOUT`). Every 2xx reply is reported to `kb_core.llm_usage.report` with its `usage` object (`llm_usage.from_openai`: `prompt_tokens` and `completion_tokens`, unknown when either is missing) before the reply is validated | **`system_prompt`, `user_prompt`** params → `messages=[{system}, {user}]`; `schema` appended to the system prompt by `system_with_schema` (`claude_cli_client.py`), as for the Claude clients | caller-supplied; `inference.toml` `[provider.openai-compatible]` (`url`, optional `api_key = { env = "NAME" }`, `completion_model`) and the task's own `model` when it sets one, validated by `_parse_openai_provider` and read by `load_openai_endpoint` |
| `src/kb_core/knowledge_base.py` — `describe_missing_entities` | background describe step: drafts a one-line description for each active entity with a blank one (instances are born blank; classes as backstop), then marks it embed-dirty. The call and `read_describe` (the reply's shape only) sit inside `kb_core.reply.watch` (call `describe_entity`); a bad reply, or a draft `clean_class_description` rejects (blank, too long or degenerate; refused after the watch block, stamped by `reply.stamp`: a well-formed reply, so it resets the route's streak of bad replies instead of counting toward the brake), leaves the entity blank, is logged as a `reply_malformed` row against the entity and counts as one of its tries in `llm_call_attempts` (subject: the entity's node id), as does any other per-entity error, which skips that entity; `entities_missing_description(route=...)` leaves held entities out before its `LIMIT` (the route is read once per sweep, and only after an unfiltered `entities_missing_description(limit=1)` found a blank entity, so an idle tick never asks a local server for its model name), so each is limited to three tries 10 and 40 minutes apart, then 30 days or a route change (a cut-off reply uses all three at once), and a reply that trips the brake ends the sweep; a `ProviderUnavailable` stops the sweep and propagates, and `entity_resolve.run_once` pauses that provider and carries on with the local re-embed/scan/judge. Describe is skipped while its own provider is paused | **`view`** — per-entity dict (name/aliases/mention snippets) from `_entity_judge_view`, rendered by `build_describe_prompt` | `describe.py` (`build_describe_prompt` + `DESCRIBE_SCHEMA`); the instance system prompt is `describe._SYSTEM_INSTANCE` expanded once per sweep by `describe.instance_system` with the `KnowledgeBase`'s preferences (the shipped words when none); the class prompt `describe._SYSTEM_CLASS` holds no marker |
| `src/kb_core/knowledge_base.py` — `judge_and_stage_candidates` | merge judge: one "same entity?" call per candidate pair (embedding-KNN arm + lexical name arm); stages confirmed pairs, blocks rejected ones, `via` provenance prefixed into the stored reason. The call and `parse_judge` sit inside `kb_core.reply.watch` (call `merge_judge`); a bad reply, or any other failure of the call or of reading its reply that is not `ProviderUnavailable` (which propagates), skips the pair (neither staged nor blocked) and the pass goes on (an error while building the views, the evidence or the prompt is not the pair's try and propagates, as before; the pairs skipped on a failed call that was not a bad reply are logged once per sweep as a count with the error type names, logger `kb_core.knowledge_base`, WARNING): the failure counts against the pair (subject `<left id>:<right id>`, route read once per sweep and only when there are candidates) in `llm_call_attempts`, a bad reply is also logged against the left entity, and a held pair is skipped on later sweeps, so each pair is limited to three tries, then 30 days or a route change; a reply that trips the brake ends the pass | **`left`/`right`/`evidence`** — per-entity views from `_entity_judge_view` plus pair graph evidence from `_pair_judge_evidence` (co-mention count = counter-evidence for people/orgs; shared co-entity count), rendered by `build_judge_prompt` | `merge_judge.py` (`build_judge_prompt` + `JUDGE_SCHEMA`; system prompt carries the pair-evidence rules and a version-of/component-of/org-vs-club relation taxonomy) |
| `src/kb_core/ingest/promotion.py` — `EntityPromotionWorker._is_meaningful` | meaningfulness gate: one "keep or code symbol?" call per NEW promotable instance group; blocks judged code symbols (`entity_instance_blocks`) so they never promote. The call and `parse_meaning` sit inside `kb_core.reply.watch` (call `meaning_gate`); a bad reply or any error that is not `ProviderUnavailable` holds the name (neither promoted nor blocked), counts against it (subject: the normalized name) in `llm_call_attempts` and, for a bad reply, logs a `reply_malformed` row; `run` reads the route and the held names once per sweep, when the first new name needs the judge (never in `__init__` or on an idle tick), and skips them, so each name is limited to three tries, then 30 days or a route change, and a reply that trips the brake ends judging for the sweep. On `ProviderUnavailable` the sweep pauses the provider and leaves new names unsettled, and skips the judge while that provider is paused; skipped when no client / `KB_INSTANCE_MEANING_GATE=off` | **`usr_msg`** — from `build_meaning_prompt(view["name"], entity_type, view["mentions"])`, where `view` = `candidate_judge_view(...)` | `prompts/meaning_judge.system.md` (+ partial `meaning_judge.examples.md`; overlay from `policy.toml [prompts] overlay_dir`, default `prompts.local/`) read via `KnowledgeBase.prompt`; `{{pref:NAME}}` markers in it are expanded by `kb_core.preferences.expand_markers` inside `PromptResolver.load`, with the `KnowledgeBase`'s preferences (the shipped words when none); `meaning_judge.py` (`build_meaning_prompt` + `MEANING_SCHEMA`) |
| `src/kb_core/denoise_instances.py` — `select_noise` (CLI `kb-denoise-instances`) | one-time backfill: same meaningfulness judge over each EXISTING active instance whose name clears the deterministic gate; flags code symbols for reversible demotion. The call and `parse_meaning` sit inside `kb_core.reply.watch` (call `denoise_instances`); a bad reply is logged as a `reply_malformed` row against the instance and the instance skipped (never demoted), and once one trips the brake the judge is not asked again in the run; any other inference error skips the instance. Only the CLI process | **`usr_msg`** — from `build_meaning_prompt(view["name"], "", view["mentions"])`, where `view` = `_entity_judge_view(node_id)` | `prompts/meaning_judge.system.md` (+ partial `meaning_judge.examples.md`; overlay from `policy.toml [prompts] overlay_dir`, default `prompts.local/`) read via `KnowledgeBase.prompt`; `{{pref:NAME}}` markers in it are expanded by `kb_core.preferences.expand_markers` inside `PromptResolver.load`, with the `KnowledgeBase`'s preferences (the shipped words when none); `meaning_judge.py` (`build_meaning_prompt` + `MEANING_SCHEMA`) |
| `src/kb_core/knowledge_base.py` — `reembed_dirty_entities` | re-embeds entities whose name/aliases/description/mentions changed (embed_dirty), batched. Its client is the engine's embedder (`engine.embedder()` in `entity_resolve_daemon.py` `main`, built by `kb_core.embedder.build_embedder`), so each vector passes the width and identity guards of the `Embedder.embed` row below. With embedding off (`[embedding] enabled = false`, `KB_EMBED_ENABLED=0`) the install has no embedder: `main` reads the switch with `kb_core.config.legacy.embedding_enabled(engine.env)`, never asks the engine for one and hands `run_once` `embed_client=None`, and `run_once` then leaves this step out (nothing under `paused`) and still describes, scans and judges. `entity_resolve.run_once` also skips this step, and still runs the scan and the judge, when the embedder is refused for the database (`EmbedderConfigError`: the dirty entities stay dirty) or while a remote embed provider is paused (`paused["embed"]`); a `ProviderUnavailable` from a remote provider pauses it, one from `local` still ends the pass | **`texts`** — per-entity embed text from `build_embed_text(_entity_embed_inputs(…))` | entity fields (no prompt template); embedder routed by `inference.toml` `[task.embed]` (`local` as shipped); `[embedding] enabled` / `KB_EMBED_ENABLED` (off: not called) |
| `src/kb_core/ingest/embedding.py` — `EmbeddingEnricher.enrich` | embeds a node's summary-or-content (title-prefixed) and stores the vector; skips when the embed-text hash is unchanged. **Two embed calls, not one**: the first `embed` call (whole-node vector), then the second (per-chunk vectors) (`node_chunks`, only when the text is long enough to span). Its client is built by `build_embedding_enricher(env, kb)` (same file) through `kb_core.embedder.build_embedder`, bound to the database the vectors go into; the ingest daemon (`_build_enrichers`) and the re-analysis daemon (`analysis/daemon.py` `main`) both pass their `kb`. An embedder refused for this database (`EmbedderConfigError`) costs only the vector: `enrich` returns `None`, the node finishes enrichment and is never marked failed. `strict=True` (used by `kb-embed-backfill` alone) re-raises instead. A remote embed provider joins both daemons' outage gates (`enrich_gate_providers`; the re-analysis `gate`), so its outage defers nodes and idles the lane. In the enrichment lane it is fed the same notes as `LLMEnricher.enrich`: those a source's `FlagEnrichment` stage queues, and every note with source `agent` and type `note`, queued by `KnowledgeBase._persist_node` and `KnowledgeBase.update` on creation or a change of its content hash, and the stored agent notes `KnowledgeBase.queue_agent_notes` queues when an operator runs `kb-embed-backfill --queue-agent-notes` (`queue_agent_notes` and `main` in `src/kb_core/embed_backfill.py`; a queued note whose vector is current for its text is not embedded again) | **`base`** (summary if present else content) → `_embed_text(title, base)` for the whole-node vector; **`text[s:e]`** per span for the per-chunk vectors | node fields (no prompt template); embedder routed by `inference.toml` `[task.embed]` (`local` as shipped) |
| `src/kb_core/embedder.py` — `Embedder.embed` (the model call is `self.client.embed(texts)`) | the seam a routed embed call goes through: the guard that the one factory, `build_embedder` (same file; a process reaches it as `Engine.embedder()` in `src/kb_core/engine.py`), puts around whichever client `[task.embed]` routes to (the two transports in the next two rows, handed out by `InferenceRouter.embedder`). It makes no call of its own and changes no text. **Before the call**, when the embedder's identity is already known (always for the remote provider, whose identity is its configured model; for `local` from the second call on, because the local model's name is learned from a reply), it is compared with the embedder the database records (`KnowledgeBase.check_embedding_identity`), and a mismatch raises `EmbeddingIdentityMismatch` with **nothing sent**. **After the reply**: anything but one vector per input → `InferenceError`; a vector that is not 1024 wide → `EmbeddingDimensionError`, which latches (every later call raises without calling the provider) and is logged once (logger `kb_core.embedder`, ERROR; a shipped command writes that line to stderr); then the identity is checked again, and only a write-path embedder (`writes=True`, the default) may record it as the database's own, only at this point. A read-path embedder (`writes=False`) compares and never writes, one lookup per call. With no `kb` bound only the width is checked. Both refusals are `EmbedderConfigError` (an `InferenceError`): a wrong setting, never a failed document | **`texts`** → passed unchanged to the routed client's `embed` | `inference.toml` `[task.embed]` and, for the remote provider, `[provider.openai-compatible]`, read as one `EmbedderConfig` (`InferenceRouter.embedder_config`); the stored identity is the one row of `embedding_identity`; caller-supplied text (no prompt template) |
| `src/kb_core/ingest/inference.py` — `HTTPInferenceClient.embed` | POSTs to KB_Inference `/embed`; the bridge all memory/entity/concept embedding goes through for the `local` provider (the shipped route for `embed`; the remote provider has its own client, next row). Built by `build_embedding_client` (`src/kb_core/inference_routing.py`), or shared with the local completion client when `InferenceRouter.embedder` is asked for no timeout. Same failure split as `complete`: unreachable or HTTP 503 → `ProviderUnavailable(provider="local")`, anything else → `InferenceError`; the ingest enrich lane gates on a `local` pause (`build_jobs`). Each reply is reported to `kb_core.llm_usage.report` as an `embed` call with no token count | **`texts`** → request body `{"input": texts}` | caller-supplied (the embed-text above) |
| `src/kb_core/ingest/openai_embeddings.py` — `OpenAICompatibleEmbeddingClient.embed` (the request is built in `_embed_batch`) | POSTs to a remote OpenAI-compatible endpoint, `<url>/embeddings`: the second embedding transport. **Note text leaves the machine when this provider is routed**; the routing shipped in `KB_Core/inference.toml` does not select it. Constructed in one place, `build_embedding_client` (`src/kb_core/inference_routing.py`, reached through `InferenceRouter.embedder`), and only when `[task.embed]` routes `openai-compatible`; the key is read from the environment variable `api_key` names at that moment and held nowhere else. Each input is clipped to 6000 characters and inputs go in batches of 32; the vectors are returned ordered by the reply's `index`, exactly one per input, or the call fails. Unreachable host, HTTP 503 and 429 → `ProviderUnavailable(provider="openai-compatible")` paused for `Retry-After` (clamped, 60 s when absent); 401 and 403 → the same, paused 15 min; a timeout, any other status (a redirect included: it is never followed) and a malformed body → `InferenceError`. The API key is replaced by `<secret>` in the reply excerpt before the excerpt is cut, and no error carries the request or its headers. The reply to each request is reported to `kb_core.llm_usage.report` as an `embed` call with the `prompt_tokens` of its `usage` object (`llm_usage.from_openai` with `embedding=True`), unknown when the endpoint sends none | **`texts`** → each clipped, then request body `{"model", "input", "dimensions"}` per batch (`dimensions` left out when the client is built with `dimensions=None`) | `inference.toml` `[provider.openai-compatible]` (`url`, `model`, `dimensions`, optional `api_key = { env = "NAME" }`, `query_instruction`, `confidence_strong` + `confidence_weak`, `send_dimensions`), validated by `_parse_openai_provider` (the block is shared with the completion client above, which reads `url`, `api_key` and `completion_model` from it) and loaded as `EmbedderConfig` by `load_embedder_config`; caller-supplied text (the embed-text above) |
| `src/kb_core/inference_probe.py` — `embed_probe` (called by `probe_remote_embed`, which keeps its refusal line, for `KB_SDK/src/ego_os/serve.py` — `remote_embedder_check`, from `main`, before the migration; and by `KB_SDK/src/ego_os/init.py` — `_probe`, from `run` and, with `--update`, from `_update`, before either file is put in place; and by `KB_SDK/src/ego_os/doctor.py` — `_embedder`, the sixth check of `kb doctor`) | The proof of an embedder: one real embed of one fixed text through the client `build_embedding_client` builds, with the probe's 5-second limit (`PROBE_TIMEOUT`) unless the caller gives another; an answer that trickles in is given up on a second after it. `kb doctor` asks once, of whichever embedder the install has (`openai-compatible`, or `local` at `KB_INFERENCE_URL`), with a 30-second limit because the server may load the model first, and prints why no vector came back (`EmbedProbe.failure`); it asks nothing with embedding off, with the key variable unset, or when the database already records another remote embedder. `kb serve` asks at start, only when `[task.embed]` routes `openai-compatible` and embedding is on. `kb init` asks once, of the endpoint it is about to write as the embedder (`--embed openai-compatible`, or `--embed ollama`, which is the same provider at Ollama's address with no key), only when the key variable the operator named is set or the endpoint needs none, and reads from the same answer whether a vector of the stored width came back (`EmbedProbe.verified`); with `--update` it asks only when it writes the routing file or switches embedding on; with `--embed none`, an unset key variable or a stated `--embed-dimensions` other than 1024 it asks nothing. A rejection (HTTP 400, 401, 403, 404, read from the error's `status`) or a vector whose width is not `EMBED_DIMENSIONS` refuses the start, or for `kb init` the writing of any file (except a 404 with `--embed ollama`, read from `EmbedProbe.status`: a model that is not pulled is a note there), in one line naming the endpoint and the status or width; no line or log carries the key, the text or the reply. Nothing answering, a timeout and any other failure are left to the reachability warning, which with embedding off leaves `embed` out of every provider's tasks (`unreachable_providers`, `embedding=False`), so the provider `embed` routes to is not asked at all. Stores nothing and binds to no database. Not counted: the client is built by `build_embedding_client` directly and has no usage sink (`kb_core.llm_usage`) | **`EMBED_PROBE_TEXT`** (a fixed constant in the same file, never a note) → `client.embed([EMBED_PROBE_TEXT])` | `inference.toml` `[provider.openai-compatible]` as `load_embedder_config` reads it: for `kb serve` through the engine's view of the environment (`engine_env`), with `[embedding] enabled`; for `kb init` from the routing file it has just rendered from its options (`--url`, `--key-env`, `--embed-model`, or for `--embed ollama` the constants `OLLAMA_URL` and `OLLAMA_MODEL`), read alone; for `kb doctor` through `engine_env`, with `[embedding] enabled` |
| `src/kb_core/consolidate.py` — `_label` (concept labeler, called from `_pass`) | one pinned-Claude "what is this cluster?" call per community that NEEDS a judgment: names/kinds/describes it or discards it as incoherent. Since the concept-stability change (migration 0059) a community makes **no call** when it carries a label lock; or matches a previous active concept, or a concept retired within `concept_revive_days` (default 30) whose verdict this code recorded, and its memory set overlaps the set the stored label was judged on (`concepts.label_basis`, else its stored members) by at least `concept_relabel_overlap` (default 0.8) and the stored name is not a placeholder; or matches a **held** cluster (a retired row with `incoherent_strikes` > 0, within `concept_hold_days`, default 30) within that same overlap, which is discarded again. Everything else is judged: new clusters, clusters moved past the overlap, placeholder names, revivals of rows retired before 0059 (no recorded verdict), and every unlocked community under `kb-consolidate --relabel`. With `KB_CONSOLIDATE_LABEL_REUSE=off` (`--no-label-reuse`) every unlocked, undismissed community is judged on every pass, as before. An incoherent verdict on an active concept retires it only on the `concept_strikes`-th consecutive one (default 2). Counted per pass as `label_calls` / `labels_reused` / `held_incoherent` in `concept_runs.stats`; a pass over unchanged input makes zero calls. Fail-open to a placeholder label built from the strongest entity names (a carried concept keeps its previous label), except `ProviderUnavailable`, which aborts the pass before any write, pauses the provider and is re-raised (`run_once`'s `_pause_on_outage`). The call and `parse_concept` sit inside `kb_core.reply.watch` (call `concept_label`): a reply that is not JSON, or whose `coherent` is not true or false (the texts `"true"` and `"false"` included), or whose `name` is of another type, or is missing or null on a coherent verdict (an incoherent one needs none), is a bad reply, which falls back like any failed call, is counted per pass as `label_failures` and is not a verdict; an applied pass also logs each one as a `reply_malformed` row (subject: the carried concept's id, else empty; `_record_bad_replies`), a preview logs none and is watched with `brake=False` (`_label(..., brake=run_id is not None)`), so its replies neither count toward nor reset the route's streak of bad replies. No limit of tries: a failed label is asked again on the next pass. Same route in CLI and daemon | **`usr_msg`** — from `build_concept_prompt(view["entities"], view["memories"], previous_name, notes=<curation-constraint notes>)`, where `view` = `concept_member_view(...)` | `prompts/concept_judge.system.md` (overlay per `policy.toml [prompts]`) read via `KnowledgeBase.prompt`; `{{pref:NAME}}` markers in it are expanded by `kb_core.preferences.expand_markers` inside `PromptResolver.load`, with the `KnowledgeBase`'s preferences (the shipped words when none); `concept_judge.py` (`build_concept_prompt` + `CONCEPT_SCHEMA`); client from `build_consolidation_clients`, resolved via `inference.toml` `[task.concept_label]` |
| `src/kb_core/consolidate.py` — `_embed_labels` | embeds each kept concept's name+description through the install's embedder (the second client of `build_consolidation_clients`, built by `kb_core.embedder.build_embedder` for the database being consolidated); best-effort, failure preserves a carried vector or leaves a new concept NULL, and that includes an embedder refused for this database. For a remote embed provider only: while its pause is in force the embedder is not called, and a `ProviderUnavailable` from it records the pause; the run commits either way. With label reuse on (the default) only concepts whose label was written this pass, new concepts and concepts with no stored vector are embedded; a reused label keeps its stored vector. With embedding off (`embedding_enabled(env)` false in `build_consolidation_clients`) no embedder is built and the second client is the marker `consolidate.NO_EMBEDDER`: nothing is embedded, the vectors stay NULL, no failure is counted, and the labelling client is never used as an embedder in its place | **`texts`** — `f"{name}\n{description}"` per kept concept | concept fields; embedder routed by `inference.toml` `[task.embed]` (as shipped `local`: Qwen via KB_Inference `/embed`); `[embedding] enabled` / `KB_EMBED_ENABLED` (off: not called) |
| `src/kb_core/consolidate.py` — `_name_lobe` (lobe labeller, called from `_plan_lobes`) | one call per concept lobe (a Leiden cluster of top-level concepts, `lobes.py` `detect_lobes`) that is **new** this pass or whose stored `name_source` is `'fallback'`. A lobe is not new when it is carried (by its warm-start token on a pass that kept the previous lobes, else by memory overlap with a previous active lobe) or **revived** (memory overlap with a lobe retired within `lobe_revive_days`, default 30, matched against its stored last membership in `concept_lobe_members`); a carried or revived lobe with an `llm` name keeps it and costs nothing, so an unchanged pass makes zero calls. A pass below `lobe_recluster_drift` does not re-cluster (existing lobes kept, new concepts placed into them), so no lobe can be new and only a `'fallback'` name is retried. Names the area of life or work the lobe's concepts share (one to four words plus one sentence). Fail-open to `fallback_lobe_name` (the two largest concepts' names), recorded as `lobe_label_failures`; `ProviderUnavailable` aborts the pass before any write, exactly like the concept labeller. The call and `parse_lobe` sit inside `kb_core.reply.watch` (call `lobe_label`): a reply that is not JSON or whose `name` is not text is a bad reply that falls back like any failed call, and an applied pass logs each one as a `reply_malformed` row (subject: the carried lobe's id, else empty), a preview none and is watched with `brake=False`, off the route's streak; an empty name stays a plain failed call, counted and not logged. No call with `--no-label` (no client) or with lobes off (`--no-lobes` / `KB_CONSOLIDATE_LOBES=off`) | **`usr_msg`** — from `build_lobe_prompt(concepts, system=system)` (`lobes.py`), where `concepts` = the lobe's kept top-level upserts (level 0, plus any sub-concept whose parent was dropped this pass, which `apply_concept_run` re-levels to a root) as `{name, kind, description, member_count}`, largest first | `prompts/lobe_label.system.md` (overlay per `policy.toml [prompts]`) read once per pass via `KnowledgeBase.prompt` in `run_once`; `lobes.py` (`build_lobe_prompt`, `LOBE_SCHEMA`, `parse_lobe`); the concept labeller's client from `build_consolidation_clients`, i.e. `inference.toml` `[task.concept_label]` (no new task) |
| `dashboard/api/app.py` — `curate_parse` (NL concept curation) | one call per command-box submission: compiles a human curation instruction into structured ops grounded in a server-built roster; FAIL-CLOSED (503 on inference error, out-of-roster references demoted to warnings); nothing written until /apply. The call and `parse_curation` sit inside `kb_core.reply.watch` (call `curate_parse`, watched with `brake=False`: a box a person types into neither counts toward nor resets the route's streak of bad replies, so it can never pause a provider): a reply that is not JSON, or whose `ops` is missing, null, not a list or holds an item that is not an object or has no `op` as text, is a bad reply, answered with the same 503 and logged as one `reply_malformed` row with an empty subject; an unknown op is a 503 that is not logged | **`usr_msg`** — from `build_curation_prompt(text, roster)`, roster = `concept_curation_roster(text)` | `concept_curation.py` (`build_curation_prompt` + `CURATION_SCHEMA`) |
| `src/kb_core/memories/query.py` — `make_query_embedders` (query_embedder), over the embedder `query_embedders` (same file) builds; the MCP server reaches it through `KB_MCP/src/kb_mcp/server.py` — `embedders_from_env` → `query_embedders`, for `main()` | the instructed retrieval vector for `search_memories` (one text) and `search_graph` (`[instructed, bare]`, one embed batch; a single text serving both roles when the embedder has no instruction). The client is the install's embedder, built by `query_embedders` through `kb_core.embedder.build_embedder` and bound to the tenant proxy `embedders_from_env` is given; it is counted (`kb_core.llm_usage`, task `embed`) and traced (`kb.llm.calls`) by that client like every other embedding: a **read path**, so each call compares the embedder with the one the served database records and never writes that record. Fail-soft to keyword-only, which includes an embedder that is not that database's own (no query text is sent when that is known beforehand). With embedding off in the environment `embedders_from_env` is given (`kb_core.config.legacy.embedding_enabled`; `main` passes the engine's view, so `[embedding] enabled = false` counts) it builds no embedder and returns `(None, None)` (so does `query_embedders`), whatever `KB_INFERENCE_URL` and the routing say: no query is embedded and a remote embedder's key variable is not read. The routing file is still validated. The confidence thresholds travel with the vector (`QueryVectors.thresholds`); an embedder with none makes the tools report `uncalibrated` | **`text`** → `config.instruct(text)[:6000]` (plus `text[:6000]` when a label vector is wanted and the instruction changed the text), where `config` is the embedder's `EmbedderConfig` | the embedder's own instruction: `kb_core.embedding.QUERY_INSTRUCTION` (`instructed-v1`) for the local provider, empty by default for a remote one (`query_instruction` in `inference.toml` `[provider.openai-compatible]`); embedder routed by `inference.toml` `[task.embed]`; host from `KB_INFERENCE_URL` for the local provider only (unset there = no embedder, keyword-only); `[embedding] enabled` / `KB_EMBED_ENABLED` (off = no embedder, keyword-only); request timeout `KB_EMBED_TIMEOUT` (default 15 s) |
| `src/kb_core/memories/query.py` — `make_query_embedders` (embedder), reached like the row above through `query_embedders` | the bare vector for `find_entity`, through the same embedder and the same read-path check as the row above; absent, like it, with embedding off | **`text`** → `text[:6000]` | no prompt template; embedder routed by `inference.toml` `[task.embed]`; `[embedding] enabled` / `KB_EMBED_ENABLED` |
| `src/kb_core/memories/facade.py` — `Memories.search`, through the query embedder `Memories.__init__` gets from `query_embedders` (`src/kb_core/memories/query.py`, the two rows above) for the engine's `KnowledgeBase`; also reached by `AsyncMemories.search` (`src/kb_core/memories/aio.py`), which runs this same method in a worker thread and adds no call site, and by the HTTP API's `POST /v1/search` (`src/kb_core/httpapi/app.py` — `_search`, run through `AsyncMemories` by the handler `search` of `build_api`), a caller of this method and no call site of its own: the listener (`src/kb_core/httpapi/__main__.py` — `main`) builds one `Memories` over its own engine, so its query embedder is this row's, and it is off unless `[http] enabled = true` | the instructed retrieval vector for one search of the Python memory API (one text, never the label vector). The same recipe, embedder and **read-path** check as the MCP server's row: built once per `Memories` by `kb_core.embedder.build_embedder` for the database the engine opened (`writes=False`), with `embed_timeout` (default 15 s) as the limit on one request, counted (`kb_core.llm_usage`, task `embed`) and traced like every other embedding. That usage record is the only write a `search(track_access=False)` can make; on a database that refuses writes the search succeeds and the record is lost, which `kb_core.llm_usage` says in one WARNING. Fail-soft to keyword-only: an embed failure, or an embedder that is not the database's own, gives no vector and `SearchResults.embedder == "unavailable"`. With embedding off in the engine's view of the environment (`[embedding] enabled = false` / `KB_EMBED_ENABLED`) no embedder is built, nothing is embedded and the result says `"off"`; with the local embedder routed and no `KB_INFERENCE_URL` in this process none is built either, and the result says `"unavailable"` (one WARNING at construction). `Memories.add` and `Memories.update` embed nothing: the ingest daemon's enrich lane does | **`query`** → `config.instruct(query)[:6000]` (the instructed text; the bare query when the embedder has no instruction). Over HTTP `query` is the request body's `query` field (`asked.query` in `_search`), at most 4000 characters | no prompt template; the embedder's query instruction; embedder routed by `inference.toml` `[task.embed]`; `[embedding] enabled` / `KB_EMBED_ENABLED`; `embed_timeout` (argument of `Memories` / `Memories.open`) |
| `KB_Core/scripts/smoke_entity_embed.py` — `_smoke` (manual smoke test, called from `main`) | the one check that exercises the REAL embed path end to end (every automated test mocks the client): KB_Core → the install's embedder → a persisted `entities.embedding` vector. Hand-run against a live stack only; no daemon or CLI reaches it. It is a **write path** (it stores entity vectors through `reembed_dirty_entities`, or `entity_resolve.run_once` with `--full`), so its embedder is the engine's, built by the one factory for the database it opens: the probe is `engine.embedder(writes=False).embed([...])` (stores nothing, records nothing), the re-embed uses `engine.embedder()`. An embedder that is not the database's own ends the run with the refusal and nothing is written. With `--full` the describe and judge roles use a direct local `HTTPInferenceClient` (the script's own, never used to embed) | **the literal probe string** → `Embedder.embed([...])`; then the entity texts of the `reembed_dirty_entities` row | no prompt template; embedder routed by `inference.toml` `[task.embed]`, the local server's address from `--inference-url` / `KB_INFERENCE_URL` |
| `src/kb_core/ingest/agent_queue_client.py` — `AgentQueueClient.complete` | one stateless completion handed to the TENANT's own machine: inserts an `llm_jobs` row and waits for the tenant's kb-agent to post the reply (hybrid tenancy). No model runs on the host for provider `agent`. A reply the agent posted is reported to `kb_core.llm_usage.report` with no token count (`_settle`): the tokens are spent on the tenant's own login and the job row carries none | **`system_prompt`, `user_prompt`** params → `llm_jobs.system_prompt` / `user_prompt`; `schema` → `llm_jobs.schema` | caller-supplied; routed by `inference.tenant.toml` (every completion task → `agent`); the client's timeout (profile `[provider.agent] timeout`, overridden by `KB_AGENT_JOB_TIMEOUT`) is stored as `llm_jobs.deadline` |
| `KB_Agent/src/kb_agent/jobs.py` — `JobRunner.run_one` → `ClaudeCli.complete` | executes one claimed `llm_jobs` row ON THE TENANT'S MAC through kb_agent's own `claude -p` subprocess (hardened: no tools, no MCP, no settings; API-key env stripped) on the tenant's own login, then posts the raw reply back to the gateway; the server's parser judges it (hybrid tenancy). A copy of `ClaudeCliInferenceClient`'s framing, not an import (kb_agent imports only the stamp module, from kb_connectors); a test pins argv + stdin byte-identical to it | **`job["system_prompt"]`** (+ `job["schema"]`, via `system_text`) → `--system-prompt`; **`job["user_prompt"]`** (note text) → stdin only; model = `job["model_hint"]`, else config `claude_model`, else `DEFAULT_MODEL` | server-built prompts via `AgentQueueClient`; the agent adds only the schema instruction, same text as kb_core. Run timeout = min(`JOB_TIMEOUT_S` 300 s, the claim's `deadline_in_s` − 10 s); under 15 s left the job is failed fast and claude never runs |

**Wiring (where the enricher is built, no direct model call):**
**Which tier answers each task lives ONLY in `KB_Core/inference.toml`**,
resolved by `kb_core.inference_routing.InferenceRouter` (registration table
`inference_routing.TASKS`; fail-loud both directions — a missing or unknown `[task.*]`
entry stops the daemons at start). Routing env vars are retired with startup warnings:
`KB_INFERENCE_PROVIDER`, `KB_CONCEPT_LABEL_PROVIDER`/`_MODEL`, `KB_ANTHROPIC_MODEL`,
`KB_CLAUDE_CLI_MODEL`.
`src/kb_core/ingest/daemon.py`'s `_build_enrichers` (ingestion phase) and
`src/kb_core/analysis/daemon.py`'s `main` (re-analysis daemon) construct
`LLMEnricher(None, passes, clients_by_pass=clients_for_passes(router, passes))`
(`src/kb_core/ingest/llm.py`). Current routing (as shipped in `inference.toml`): entity_gate,
discover_classes, classify_memory, curate_parse →
claude-cli on `claude-haiku-4-5-20251001` (the `[provider.claude-cli]` default);
concept_label → claude-cli on `claude-sonnet-5` (per-task override); extract_entities →
claude-cli on `claude-haiku-5-5` at `effort = "xhigh"`; doc_kind, describe_entity,
merge_judge, meaning_gate → claude-cli on `claude-haiku-5-5` (per-task override), so
they never queue behind the single-flight local server; as shipped ALL embeddings →
local. `embed` may route only to an embedding provider (`local` or `openai-compatible`),
and `load_routing` enforces that. No provider is embedding-only any more
(`EMBED_ONLY_PROVIDERS` is empty): a completion task may route to `openai-compatible`,
whose one `[provider.openai-compatible]` block then serves both kinds with one `url` and
one key. Such a task takes its model from its own `model` line or the block's
`completion_model` and is refused at load, by name, when it has neither; it takes no
`effort` and no `timeout`. The block's `model` and `dimensions` are the embedder's and are
required only when `[task.embed]` routes there, so the embedding model is never a
completion task's default. The embedder's settings (provider, model, width,
query instruction, confidence thresholds, key reference) load as one `EmbedderConfig`
(`load_embedder_config`, also `InferenceRouter.embedder_config`); for `local` the
instruction and thresholds are the built-in ones. No chat task routes local as shipped.
The three `knowledge_base.py` entity rows (describe / merge judge / re-embed) run in
`kb-mcp-entity-resolved` (`src/kb_core/entity_resolve_daemon.py`) via
`run_once(kb, describe_client=…, judge_client=…, embed_client=…)` — each role resolved
independently (`[task.describe_entity]` / `[task.merge_judge]` / `[task.embed]`), ordered
describe → re-embed → judge so a fresh description is embedded the same tick. The first
two clients come from the daemon's router; the embed client is `engine.embedder()`, the
one factory's embedder bound to the daemon's database, or None with embedding off, when
the install has no embedder and the re-embed step is left out. "Local" is the shipped route for
`embed`, no longer a property of the call: a remote embed provider is gated per role like
the other two, and a refused embedder costs the re-embed alone.
The meaningfulness gate (`EntityPromotionWorker._is_meaningful`) runs in the **ingestion**
daemon's promotion sweep: `build_jobs` resolves `[task.meaning_gate]`, gated by
`KB_INSTANCE_MEANING_GATE` (default on; `off` → no client → gate skipped, promote-all as
before) and by its `llm_passes` argument (the `kb.toml` switch below; false → no client,
whatever the variable says).
The three `consolidate.py` rows run with clients from
`build_consolidation_clients(env, pool=…, kb=kb)` in both `kb-consolidate` and
`kb-mcp-consolidated` — the name survives as a test seam but is now
`(router.client_for("concept_label"), build_embedder(env, kb, writes=writes, router=router))`:
one router for both, and the embedder from the one factory, bound to the database. The daemon
and `kb-consolidate --apply` store what they embed and build a write-path embedder; a
`kb-consolidate` preview stores nothing and passes `writes=False`, so its label embeds are
compared with the database's recorded embedder and never record or adopt it. With embedding
off the second item is `consolidate.NO_EMBEDDER` and no embedder is built. A failed label falls back
to a placeholder; a failed embed preserves a carried vector or leaves a new concept NULL
for a later run. The lobe labeller (`_name_lobe`) shares the concept labeller's
client and falls back to a placeholder lobe name.
`build_inference_client` (`ingest/inference.py`) builds the local, `claude` CLI, Messages
API and agent-queue clients from a provider's name. It is handed no routing block, so it
refuses `openai-compatible` (an `InferenceError` that names `InferenceRouter` and
`build_completion_client`) and never falls through to the local client for it.
The dashboard API gains its first inference dependency here: `curate_parse`
(`dashboard/api/app.py`) builds a client via `build_inference_client(env)` **lazily, on
demand**, inside the `POST /api/concepts/curate/parse` handler — one client per request,
not built at app startup. Unlike every other row above, this path is fail-CLOSED: an
inference error returns a 503 and writes nothing (curation is a write path); the
companion `POST /api/concepts/curate/apply` endpoint never calls inference at all — it
only dispatches already-structured ops.

## KB_Retrieval — the equivalence proof (its one-time read-path completion call is gone)

Deliberately IN scope, not exempted: the policy's trigger list names a `complete`/`chat`/
`embed` call explicitly, and both rows below are real calls, not mocks.

**This section once held the system's only inference completion call on a READ path** — the
crawl's LLM hop judge, since deleted after a benchmark showed it losing recall to the
deterministic judge at far higher latency (retest trigger and resurrection path:
`KB_Retrieval/src/kb_retrieval/negatives.py`'s `agentic_hop_judge` entry). What
remains here are two `/embed` calls in service of the equivalence proof and the benchmark's
knob sweeps — no completion call, no prompt template, the same shape as every other embed row
in this file.

| Call site | What it does | Input-context variable | Prompt / config source |
|---|---|---|---|
| `KB_Retrieval/scripts/prove_equivalence.py` — `main` | embeds each golden query so the live proof compares `kb.search()` and `HybridStrategy.search()` under an actual hybrid (FTS+kNN) query, not just the FTS-only path. Direct local client, not routed: measures the local model | **`instruct_query(text)[:6000]`** — `text` = `item["request"]` from `evals/retrieval/golden.jsonl` → `HTTPInferenceClient.embed([...])` | `kb_core.embedding.QUERY_INSTRUCTION` |
| `evals/retrieval/ablations.py` — `main` | the 2×2 benchmark's in-process knob sweeps (`flat_reserve`, `bridge_fanout`, `ablate`): embeds each distinct golden item (SET-FLAT + SET-PACKAGE) ONCE, cached in `vectors` by item id and reused across every sweep config, so `ClusterCrawlStrategy.search()` runs under a real query vector rather than the degraded no-embedding path. Direct local client, not routed: measures the local model | **`instruct_query(text)[:6000]`** (plus the bare `text`, for the label vector) — `text` = `it["request"]` from `evals/retrieval/golden.jsonl` / `golden_package.jsonl` → `HTTPInferenceClient.embed([...])` | `kb_core.embedding.QUERY_INSTRUCTION` |
| `evals/retrieval/shadow.py` — `Embedder.__call__` | the write-free shadow replica's query vectors (cached). Direct local client, not routed: measures the local model | **`text`** → `(prefix.format(q=text) if prefix else text)[:6000]` | `QUERY_INSTRUCTION` by default, or `BARE` (`BARE` embeds the raw text) |

## evals/extraction — the extraction-quality harness

Two call sites, on opposite tiers: the harness replays the corpus through the **local** model
under test, then adjudicates the results with **Claude**. Both are real completion calls, so
both are in scope; neither runs in production, and neither writes to the graph.

| Call site | What it does | Input-context variable | Prompt / config source |
|---|---|---|---|
| `evals/extraction/run.py` — `call` | one stateless `/chat` turn per frozen corpus record, replaying the production `extract_entities` pass through whichever model KB_Inference is serving. Structured output is forced with the production schema; the session is purged after every turn so no history leaks between records | **`user`** — `render_template(p.user, rec)` in `main`, where `p` is the live `extract_entities` pass and `rec` a frozen corpus record; passed to `call` as `user` and posted as `body["message"]` | prompts read LIVE from `KB_Core/enrichment.toml` (`prompts/entities.system.md` + `schemas/entities.json`) — deliberately not copied, so a prompt edit is measured rather than missed. Model comes from the server, not the harness |
| `evals/extraction/judge.py` — `main` | pooled adjudication: one call per corpus record, grading the shuffled union of every arm's anchors as valid/invalid and proposing anchors all arms missed. Pinned to Claude so the judge is never the model under test; `hardened=True` because the memory text is untrusted corpus content reaching a tool-bearing subprocess | **`system`, `user`** — from `build_prompts(record, candidates, rubric)`, where `candidates` = `pool_candidates(...)` and `rubric` is read from the production entities prompt | `judge.py` (`JUDGE_SYSTEM` + `JUDGE_SCHEMA`), with the rubric embedded live from `KB_Core/prompts/entities.system.md`, raw: its two `{{pref:}}` lines go to the model unexpanded, beside the unexpanded `{{include:}}` and `{{taxonomy}}` lines; model from `KB_EXTRACTION_JUDGE_MODEL` (default `claude-sonnet-5`) |

## Enrichment bench (private tooling, not exported)

A model-comparison harness kept outside the exported tree because it replays real notes.
Listed here because its calls are real completions; none runs in production and none
writes to the graph.

| Call site | What it does | Input-context variable | Prompt / config source |
|---|---|---|---|
| `private/evals/enrichment_bench/run.py` — `main` (inner `one`) | one `claude -p` call per frozen record and task, replaying a production pass (extract, discover, classify, doc kind, gate) or the meaningfulness judge through the arm under test; records the reply, latency and token usage | **`system`, `user`** — from `prompts_for(task, rec)`: `render_template(p.user, ctx)` over the frozen record, or `build_meaning_prompt(...)` | the live `enrichment.toml` passes and `meaning_judge.system.md`, overlay and policy applied |
| `private/evals/enrichment_bench/judge_more.py` — `main` (inner `one`) | grades anchors that have no verdict yet (or, with no verdicts at all, the whole pooled listing) with the extraction judge's own model, prompt and schema, then rescores every arm | **`system`, `user`** — from `evals/extraction/judge.py`'s `build_prompts(record, fresh, rubric)` | `JUDGE_SYSTEM` / `JUDGE_USER` in `evals/extraction/judge.py`; rubric = `KB_Core/prompts/entities.system.md`, raw: its two `{{pref:}}` lines go to the model unexpanded, beside the unexpanded `{{include:}}` and `{{taxonomy}}` lines |

## KB_Inference — engine (raw Ollama calls)

Where text actually hits the model. KB_Core never calls these directly — only over HTTP.

| Call site | What it does | Input-context variable | Prompt / config source |
|---|---|---|---|
| `conversation.py` — `ConversationManager.chat` | sync chat turn via `ChatOllama.invoke` | **`message`** (full prompt = system + history + turn, assembled in `Session.build_messages`, `conversation.py`) | per-session system prompt |
| `conversation.py` — `ConversationManager.achat` | async chat turn via `ChatOllama.ainvoke` | **`message`** (see `build_messages`, `conversation.py`) | per-session system prompt |
| `conversation.py` — `ConversationManager.astream` | streamed chat via `ChatOllama.astream` | **`message`** (see `build_messages`, `conversation.py`) | per-session system prompt |
| `embeddings.py` — `EmbeddingService.embed` | sync text→vectors via `OllamaEmbeddings.embed_documents` | **`texts`** | — (embedding model) |
| `embeddings.py` — `EmbeddingService.aembed` | async text→vectors via `OllamaEmbeddings.aembed_documents` | **`texts`** | — (embedding model) |

**Decoding settings apply to every row above.** `ConversationManager` builds one `ChatOllama`
for all three chat call sites, so `temperature`, `seed`, `keep_alive`, `num_ctx`,
`num_predict` and `reasoning` are properties of the manager, not of an individual call.
`reasoning` (env `OLLAMA_THINK`, Ollama's `think`) is **tri-state**: unset
leaves the decision to the model, which is not the same as `false`. It is read once at process
start, so changing it requires a service restart — `kb-model.sh use TAG --think on|off|default`
does the write, restart, and verification. `/health` reports the live value.

**HTTP entrypoints (thin wrappers over the above):**

| Endpoint | Handler | Input-context variable |
|---|---|---|
| `POST /chat` | `server.py` `chat` → `manager.achat` | `req.message` (+ `req.system_prompt`) |
| `POST /chat/stream` | `server.py` `chat_stream` → `manager.astream` | `req.message` |
| `POST /embed` | `server.py` `embed` → `embedder.aembed` | `req.input` → `texts` |

`chat` and `embed` answer **503 + `Retry-After`** (`KB_INFERENCE_RETRY_AFTER`, default 30 s)
when the Ollama call fails because Ollama is unreachable or answered 503
(`server.py` `upstream_unavailable` / `_unavailable`); every other model error stays a 500.
KB_Core's `HTTPInferenceClient` maps that 503 to a `local` provider pause, not a node failure.

Every endpoint sits behind `server.py`'s `ExposureGuard` (loopback Host header and client,
plus `KB_INFERENCE_TOKEN` as a bearer token when set). Callers send the token through
`kb_core.ingest.inference.inference_auth_headers` (`HTTPInferenceClient` does it on every
request). Session read-back (`GET /sessions`, `GET /sessions/{id}`) returns the prompts fed
to the model and is off unless `KB_INFERENCE_DEBUG_SESSIONS=1`.

> **`/embed` consumer:** while `[task.embed]` routes `local` (the shipped route; a remote
> route sends nothing here), `EmbeddingEnricher` (`ingest/embedding.py`) embeds each node during the
> enrich and recrawl phases via `HTTPInferenceClient.embed`, wrapped by the embedder
> `kb_core.embedder.build_embedder` builds; `kb-embed-backfill` fills missing vectors only
> (it never replaces one, and stops when the configured embedder is not the database's own;
> its input is `KnowledgeBase.unembedded_nodes`, every node with no vector, or with
> `--enriched-only` just the notes that finished enrichment without one). With `--stale`
> (`embed_backfill.py`, `stale_backfill`) its input is `KnowledgeBase.embedded_nodes`, every
> node that has a vector, and it calls `EmbeddingEnricher.enrich` only for the ones
> `EmbeddingEnricher.is_current` (the enricher's own hash gate) says were embedded from
> older text: the same embed calls, replacing those vectors.
> The **read** path is also a consumer: `kb.search()` is a
> hybrid FTS+kNN ranker whose query vector KB_MCP fetches through this endpoint when the
> local embedder is the routed one (`KB_MCP/src/kb_mcp/server.py`'s `embedders_from_env`,
> which calls `kb_core/memories/query.py`'s `query_embedders`, through the same `build_embedder`; fail-soft to FTS-only, and never built with embedding off), and the search tools send the instructed
> query (and `search_graph` also the bare one, for concept/entity routing) in one batch;
> `find_entity` sends the bare name.

## Coverage

The tables above are the complete set of local-LLM call sites. The history of how each row
was added, moved or removed lives in the git log, not here; this section keeps only what a
future sweep needs.

Reproduce the sweep (from the repo root, `grep -rinE` with `--include={*.py,*.ts,*.tsx,*.js}`,
excluding `.venv node_modules __pycache__ .git dist build backups`):

- **Model clients:** `ChatOllama|OllamaEmbeddings|ChatAnthropic|ChatOpenAI|OpenAI\(|Anthropic\(|llama_cpp|vllm|transformers|HuggingFace|SentenceTransformer|genai|cohere|mistralai|together|replicate|groq`
- **Invocations:** `\.ainvoke\(|\.invoke\(|\.astream\(|\.embed_documents|\.aembed_documents|\.embed_query|messages\.create|\.completions|\.complete\(|\.embed\(|\.aembed\(|\.achat\(`
  (`\.embed\(` matters: it is the form **every** KB_Core embed call uses; without it the
  regex cannot find most of the embed rows above.)
- **HTTP callers:** `KB_INFERENCE_URL|/chat|/chat/completions|/embed|/embeddings|HTTPInferenceClient|InferenceClient|OpenAICompatibleEmbeddingClient|OpenAICompatibleCompletionClient`
- **New top-level directories** need sweeping too: a call site in a directory nobody sweeps
  (such as the extraction harness's `/chat` call) is easy to miss.

**Checked and confirmed NOT inference call sites** (so they aren't re-investigated each sweep):

- **KB_Frontend** — "inference" only appears in error handling (classifying `InferenceError`
  timeouts as retryable, `lib/ingest.ts`); its `/api` calls go to the **dashboard API** (`:8000`),
  not the inference server (`:8001`). No chat/embed calls.
- **Dashboards** — `KB_Core/dashboard` has one model call, the NL concept-curation endpoint `curate_parse` (see the KB_Core table above and
  its wiring paragraph) — everything else in `dashboard/api/app.py` is
  parse-args/call-core/format.
- **KB_MCP** — thin transport; holds no **completion** call site of its own (engine logic lives
  in KB_Core, retrieval policy in KB_Retrieval), and `server.py` builds no completion client
  and no embedding client either: its optional query embedder is the install's routed
  embedder, built by `kb_core.embedder.build_embedder` (absent, so keyword-only, when the
  local embedder is routed and `KB_INFERENCE_URL` is unset, and when embedding is off).
  The call site itself, the query-vector recipe `make_query_embedders`, is in the engine
  (`src/kb_core/memories/query.py`, the rows above); `KB_MCP/src/kb_mcp/server.py` — spelled
  in full because a bare `server.py` is ambiguous with `KB_Inference/server.py` — holds only
  the wrapper `embedders_from_env`, which reads `KB_EMBED_TIMEOUT`, keeps stdout clear of the
  routing warnings and calls `query_embedders`.
- **`evals/retrieval/off_corpus.py`** and **`evals/retrieval/run.py`** — they only call the
  already-mapped `search_memories`/`search_graph` MCP tools.
- **`evals/extraction/capture.py`** — reads Postgres read-only and writes JSONL; it contacts
  no model.
- **`KB_Inference/embeddings.py`'s `__main__` block** — `svc.embed(...)` inside `if __name__ == "__main__"`, a
  standalone smoke block. Not a distinct call site: it reaches the model through the already
  mapped `EmbeddingService.embed` (`embeddings.py`). Same for
  `KB_Inference/conversation.py`'s `Session` facade, a facade delegating to the mapped `achat`/`astream`.

### Notes that apply across rows

- **Token counts and the daily ceiling (`src/kb_core/llm_usage.py`).** No call site, input
  variable or prompt moved. Each client in the KB_Core table reports every reply it
  receives to `llm_usage.report`, which writes one upsert into the `llm_usage` table
  (migration `0065_llm_usage`) of the database its router was built over:
  `InferenceRouter(env, pool=pool)` in the daemons, `InferenceRouter(env, usage=kb)`
  where there is no pool (`build_embedder` in `src/kb_core/embedder.py`, `main` in
  `src/kb_core/denoise_instances.py`, `curate_parse` in `dashboard/api/app.py`).
  `InferenceRouter._record_usage` hands each client it builds the sink and the ceiling.
  A row is keyed by UTC day, provider (as `inference_limits.budget_key` names it, so
  `claude-p` counts as `claude-cli`), task and model. The task of a completion is the
  name `kb_core.reply.watch` was given, mapped by `llm_usage.task_of` onto
  `inference_routing.TASKS` (`denoise_instances` is `meaning_gate`, `lobe_label` is
  `concept_label`, a name the table does not hold is `other`); an embedding is `embed`.
  A reply with no usable count is a call with unknown tokens and adds none. With
  `daily_tokens = N` in a `[provider.*]` block of the routing file, the record that
  brings the provider's day to N writes a `provider_pause` row until the next 00:00 UTC
  with the statement `KnowledgeBase.pause_provider` runs (`llm_usage.PROVIDER_PAUSE_SQL`).
  A call under `watch(brake=False)` (`curate_parse`, a consolidation preview) and an embed
  through `InferenceRouter.embedder(timeout=...)` (a search query) are counted and never
  write the pause. Not counted: `embed_probe`; the clients `evals/`,
  `KB_Retrieval/scripts/prove_equivalence.py` and
  `KB_Core/scripts/smoke_entity_embed.py` build directly; KB_Inference's own Ollama
  calls; and what a tenant's kb-agent spends. A record that cannot be written never
  changes the call: it is logged at WARNING and dropped. A new router
  must be given `pool=` or `usage=`, and a client built outside the router is not
  counted: `KB_Core/tests/test_reply_call_sites.py` holds both lists.
- **Prompt preferences.** An install's `[preferences]` reach the model only as engine-written
  sentences at fixed `{{pref:NAME}}` markers (the table in `kb_core.preferences`): in
  `prompts/entities.system.md`, `meaning_judge.system.md`, `concept_judge.system.md`,
  `doc_kind.system.md` and `describe._SYSTEM_INSTANCE`. With nothing set every marker renders
  the shipped words, so the text sent is unchanged. No call site, input variable or prompt
  file moved when the markers were added. The lobe labeller's, the merge judge's, the class
  describer's and the curation parser's prompts hold no marker, and neither does any user
  template.
- **Which preferences a prompt is rendered with.** The `[preferences]` of the engine's own
  config, handed by `Engine.kb` (`engine.py`) to `KnowledgeBase` (and through it to
  `KnowledgeBase.prompt` and `describe_missing_entities`), and by `_build_enrichers`
  (`ingest/daemon.py`) and `main` (`analysis/daemon.py`) to `load_passes` from that same
  `KnowledgeBase`'s `preferences`, so a process sends one version of each prompt. A process
  started without `KB_CONFIG`, every tenant engine and `enrich_gate_providers` (it reads
  pass names only) render the shipped words, and so do `evals/extraction/run.py` and
  `capture.py`, through `load_passes()`. `evals/extraction/judge.py` `main` and
  `private/evals/enrichment_bench/judge_more.py` `main` do not render the prompt: they
  embed the raw `entities.system.md` as the judge's rubric, so it carries the two
  unexpanded `{{pref:}}` lines beside the unexpanded `{{include:}}` and `{{taxonomy}}`
  lines, and a judge prompt built since the markers were added is not byte-identical to
  one built before. No call site, input variable or prompt file moved.

- **Entity extraction `confidence` means anchor durability**, not textual groundedness: "would
  a different note, written months from now, use this same name for this same thing?" — the
  same question `meaning_judge.py` asks, so extraction confidence is a cheap predictor of that
  second pass. Groundedness is near-constant by construction (you can only extract what the
  text contains), so it does not predict the meaning judge.
  `schemas/entities.json` keeps the 0.9/0.6/0.3 enum; `ingest/llm.py` keeps the bottom band
  and `knowledge_base.promotable_entities` withholds entity *creation* from an all-bottom-band
  group instead.
- **Enrichment concurrency.** `EnrichmentWorker.run` (`ingest/enrichment.py`) processes its
  claimed batch on a `ThreadPoolExecutor` when `KB_ENRICH_CONCURRENCY` > 1 (default **1**, the
  serial loop). Only the ACROSS-node loop is widened: passes within a memory stay ordered,
  because they are a dependency chain (`entity_gate` must be able to suppress the entity
  passes before they run, and later user templates interpolate earlier pass outputs). Two
  ceilings: a task routed `local` goes to the single-flight KB_Inference server, so the
  speedup is bounded by the local share, not linear; and `daemon.main` sizes the pool as
  `max(4, concurrency + 4)` so worker threads do not stall on `PoolTimeout`. Each claude-cli
  call is one `claude -p` subprocess, so concurrency N means N live subprocesses and N× the
  rate-limit and auth-expiry exposure.
- **Two scheduler lanes** (`run_lanes`, `ingest/scheduler.py`): enrichment + promotion (the
  LLM jobs) tick on a slow lane while source pulls and webhook drains tick on a fast lane, so
  an enrichment batch never blocks ingestion.
- **Describe/judge evidence selection.** `_entity_judge_view` (feeding describe, merge judge
  and denoise) picks its 5 mention snippets in this order: the memory titled with the
  entity's canonical name (its own page), then `entity_links.role = 'subject'`, then link
  `weight`, then recency (both boolean keys coalesced to false), and reads
  `left(content, 1200)`. The shared `_mention_lines` passes each snippet through
  `entities.mention_snippet`, which skips leading header/metadata lines such as `#` headings
  and `**Participants:**`. `candidate_judge_view` (the meaning gate) also uses that helper
  but reads `left(content, 200)` in recency order, so a long email header can shrink its
  snippet to a short body fragment, though never to empty: an all-boilerplate window falls
  back to the raw text.
- **The memory's folder path** ("Filed under", humanized by `paths.humanize_path`) is part of
  the input context of the four enrichment system prompts, the mention snippets in
  `_entity_judge_view` / `candidate_judge_view`, and `concept_member_view` memory tuples.
  Embed texts deliberately leave it out (adding it would dirty every vector).
- **The extraction eval harness** (`evals/extraction/run.py`) replays through KB_Inference, so
  it measures the local model even when `extract_entities` is routed to claude-cli in
  production — keep that in mind when reading its numbers against production.
- **Where the routing and prompt files are found.** `inference.toml` (read by
  `inference_routing._read_toml`) and `enrichment.toml` (read by `ingest/llm.py`,
  `load_passes`; `prompts.py`, `prompts_base_dir` follows the same file) are located by one
  rule, `kb_core/defaults.py`,
  `locate`: an explicit path; else the variable (`KB_INFERENCE_ROUTING`,
  `KB_ENRICHMENT_CONFIG`) when it is set, and a missing file there keeps its old result
  (`RoutingError`, or no passes) instead of falling through; else the file in the working
  directory; else the copy packaged in an installed wheel (`kb_core/_defaults`, filled from
  the single copies in `KB_Core/` by `pyproject.toml`'s `force-include`); else the copy at
  the root of a checkout. Each file under `prompts/` or `schemas/` is then looked for one by
  one: beside the `enrichment.toml` in use and, when it is not there, in the engine's
  shipped copy (`kb_core/defaults.py`, `shipped`), through `PromptResolver.path_for`
  (`prompts.py`) and `load_passes` (its inner `_beside`, `ingest/llm.py`). A file the
  install brings beside its enrichment file still wins, so a row's "prompt / config
  source" is the install's own file where there is one and the shipped file wherever the
  install's enrichment file has none beside it; a process run from `KB_Core/` reads the
  same files as before. No call site moved.
- **`[enrichment] llm_passes = false` gates every completion call a service makes.** A
  `kb.toml` key with no variable. Its default depends on how the process is configured:
  **false** for a `kb.toml` that leaves it out and for an `EngineConfig` built in code,
  **true** for a process with no `kb.toml` (`config/legacy.py`, `legacy_values`, and
  `Engine.llm_passes` when no config was resolved) and for a tenant's engine
  (`tenancy.py`), so an install from before the key existed runs what it ran. Off, the
  ingest daemon (`ingest/daemon.py`, `main`) hands `llm_passes=False` to `_build_enrichers`
  (no `load_passes`, so no `LLMEnricher` and no pass client), `enrich_gate_providers` (no
  `load_passes`) and `build_jobs` (no meaning-gate client, so
  `EntityPromotionWorker._is_meaningful` is never called and its prompt is not read); its
  `EmbeddingEnricher.enrich` calls are unchanged. The re-analysis (`analysis/daemon.py`),
  entity-resolve (`entity_resolve_daemon.py`) and consolidate (`consolidate_daemon.py`)
  daemons stop in `main` through `kb_core.engine.require_llm_passes`, before they migrate
  or build a client, so none of their rows is reached. `kb serve` (`KB_SDK/src/ego_os/serve.py`,
  `drop_model_services`) does not start those three. The checkout's one-shot
  `kb-consolidate` (`consolidate_cli.py`, `main`), `kb-denoise-instances`
  (`denoise_instances.py`, `main`) and the dashboard's `curate_parse`
  (`dashboard/api/app.py`) do not read the switch. With the switch off the reachability
  probe leaves the completion tasks out too (`inference_probe.unreachable_providers`,
  `completions=False`, as `ego_os.serve.inference_warnings` calls it), so a provider that
  only they route to gets no request. On, every call site is
  reached exactly as before; no call site, input variable or prompt file moved.
- **A `kb.toml` takes the place of those variables.** In a process that `KB_CONFIG` points
  at a `kb.toml`, `[files] inference` and `[files] enrichment` stand in for
  `KB_INFERENCE_ROUTING` and `KB_ENRICHMENT_CONFIG`, and `[embedding] enabled` for
  `KB_EMBED_ENABLED` (off means the install has no embedder at all:
  `build_embedding_enricher` (`ingest/embedding.py`) builds no `EmbeddingEnricher`, so
  notes get no vector; `entity_resolve_daemon.main` builds no embed client, so
  `KnowledgeBase.reembed_dirty_entities` is not called; `build_consolidation_clients`
  builds none, so `consolidate._embed_labels` embeds nothing; and
  `embedders_from_env` gives the MCP server no query embedder. No embedding provider is
  asked anything, the start-up probe and the key of a remote embedder included. A
  `kb.toml`, or a config built in code, that leaves `[embedding]` out is off
  (`kb_core.config.models.Embedding`), so such an install reaches no embed call site
  until it writes `enabled = true`. The variable means the same in an install with no
  `kb.toml`, where embedding is on unless the variable turns it off
  (`config.legacy.embedding_enabled`), and a tenant's engine follows the variable
  (`tenancy.py`). Two things do not read the
  switch: `kb-embed-backfill`, the operator's own command, embeds what it is run for, and
  the health signals (`kb-healthcheck`, the dashboard's `/healthz`) still ask the provider
  `embed` routes to). They reach the call
  sites through the engine's view of the environment (`kb_core/engine.py`, `engine_env`,
  read as `engine.env`), and every router in such a process is built from that view, so
  one install has one routing table: the ingest daemon (`ingest/daemon.py`,
  `_build_enrichers`, `enrich_gate_providers` and `build_jobs`, whose `env` argument routes
  the promotion meaning gate), the re-analysis, entity-resolve and consolidate daemons,
  `kb-consolidate` (`consolidate_cli.py`, `main`), `kb-denoise-instances`
  (`denoise_instances.py`, `main`), `kb-embed-backfill` (`embed_backfill.py`, `main`),
  kb-mcp (`KB_MCP/src/kb_mcp/server.py`, `main`, through `embedders_from_env` and
  `kb_core/memories/query.py`'s `query_embedders`) and
  the dashboard's `curate_parse` (`dashboard/api/app.py`, from the owner context's engine).
  Three readers that make no model call still look only at the process environment and so
  ignore `[files]`: the module-level `shipped_prompt` in `prompts.py`, `claude_cli_in_use`
  in `claude_auth.py` (the dashboard's credential banner and `kb-healthcheck` ask it
  whether any task routes to claude-cli) and the `kb-policy` command. With no `kb.toml`
  named the view is the process environment itself and nothing changes.
- **The Claude CLI's sign-in is asked, and that is not a model call.**
  `cli_login_status` (`src/kb_core/ingest/claude_cli_client.py`) runs `<claude> auth
  status` with the environment it is given less the two API-key variables, within five
  seconds, and reads `loggedIn`, `authMethod` and `loginExpiresAt` from what it prints.
  It sends no text to a model, reads no file of the CLI's, and returns neither an email
  address nor a token. It has no input-context variable and no prompt. Three callers:
  `claude_cli_unready` (`src/kb_core/inference_probe.py`), which runs it only when a
  completion task routes to `claude-cli`, and which `claude_cli_warnings`
  (`KB_SDK/src/ego_os/serve.py`, from `main`) asks at the start of `kb serve`, only with
  `[enrichment] llm_passes = true`; `_claude_login` (`KB_SDK/src/ego_os/init.py`, from
  `run`), only when `kb init` is given or answered `--llm claude-code`, with `--update`
  too (which does not ask when the option is left out); and `claude_auth_status`
  (`src/kb_core/claude_auth.py`), for the dashboard's banner and `kb-healthcheck`, only
  when a task routes to `claude-cli`. `kb init --llm claude-code` adds no call site and
  no routing default: it writes an `inference.toml`, through `render_routing`
  (`src/kb_core/inference_routing.py`), that sends the ten completion tasks to
  `claude-cli` with the models the shipped routing names, and switches the passes on
  only when the CLI says it is signed in. The shipped routing itself is unchanged.
- **Strict replies.** A structured reply is parsed by `kb_core.reply.parse_reply` inside
  `kb_core.reply.watch`, at the call site that reads it; no call moved for this. The check
  enforces JSON Schema's `type`, `properties`, `items` and, in the small "what this code
  reads" shape beside each declared one (`TARGET_READS` in `ingest/llm.py` for the five
  enrichment passes), `required`: a reply that is not JSON, lacks a key the code reads, or
  holds a value of the wrong JSON type (the texts `"true"` and `"false"` where a flag is
  asked for among them) is a `MalformedReply`, which carries the place in the reply and
  what was expected there, never a value from it. Enums, lengths, counts and extra keys are
  accepted unchecked; any other JSON Schema keyword in an enrichment file's shape is
  refused when the passes load, and so is a shape whose type at a place `TARGET_READS`
  reads for the pass's target excludes the type read there (`load_passes`, through
  `kb_core.reply.check_reads`; the shipped shapes are held to the same places with equal
  types by `test_every_read_shape_agrees_with_the_shape_the_call_declares`). `watch` stamps the call and the route (read after the
  call, as provenance always was) and trips a brake after ten bad replies in a row on one
  route, each within an hour (the length of the pause) of the one before; the curation box
  and a consolidation preview, which records nothing, are watched without the brake, so
  they neither count toward nor reset the streak. A route whose model is unknown
  (`<provider>:?`, a failed read of a local server's model name) is the same route as any
  of its provider's for the streak (`reply.same_route`) and for the stored tries
  (`enrich_retry.same_route_sql`, in `HELD_SQL`, `KnowledgeBase.note_call_failure`,
  `KnowledgeBase.enrichment_tries` and `enrich_retry.RETRY_CANDIDATES_SQL`). A note's
  tries are counted over every route its enrichment passes ride now, by the worker
  (`EnrichmentWorker._settle_bad_reply`) and by the retry sweep
  (`KnowledgeBase.requeue_transient_failures`, given `enricher_routes` by the ingest
  daemon), so the waits between them follow the note's tries, not one route's. The local and the Anthropic routes report a
  reply cut off at the token limit (`MalformedReply.cut()`); `claude-cli` and the `agent`
  route have no such flag, so a cut reply there fails the check like any other. The
  `agent` route's reply is checked where the host reads it, at the same call site, after
  the tenant's machine posts it back.
