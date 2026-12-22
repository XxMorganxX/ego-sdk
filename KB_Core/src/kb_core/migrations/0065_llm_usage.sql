-- Token counts of the model and embedding calls the engine makes, as each provider
-- reports them: one row per UTC calendar day, provider, routing task and model. Written
-- by kb_core.llm_usage.record after every reply a client received, read by `kb usage`,
-- and summed per provider and day when `daily_tokens` sets a ceiling in inference.toml.
--
-- `provider` is the name the concurrency budget is kept under, so `claude-p` is counted
-- as `claude-cli`. `task` is a routing task (kb_core.inference_routing.TASKS) or `other`,
-- never a name an operator wrote. `model` is the model the client was configured with,
-- or '' where the engine has not learned it (the local server's, before its first
-- answer about itself).
--
-- `calls` is every reply received. `unknown_calls` is how many of them carried no token
-- count that could be read (a provider that reports none, a text-mode `claude -p`): such
-- a call adds nothing to the four token columns, which are therefore a lower bound
-- whenever `unknown_calls` is above zero. Nothing here is ever estimated, and no row
-- holds a prompt, a reply or a note.
CREATE TABLE llm_usage (
    day                date   NOT NULL,
    provider           text   NOT NULL,
    task               text   NOT NULL,
    model              text   NOT NULL DEFAULT '',
    calls              bigint NOT NULL DEFAULT 0,
    unknown_calls      bigint NOT NULL DEFAULT 0,
    input_tokens       bigint NOT NULL DEFAULT 0,
    output_tokens      bigint NOT NULL DEFAULT 0,
    cache_read_tokens  bigint NOT NULL DEFAULT 0,
    cache_write_tokens bigint NOT NULL DEFAULT 0,
    PRIMARY KEY (day, provider, task, model)
);
