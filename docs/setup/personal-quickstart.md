# Quickstart: search your notes from Claude Code

For a person with a folder of Markdown notes. **What you get:** you ask Claude Code a
question in your own words, and it finds the note that answers it even when the two share no
word. One program, `kb serve`, reads the folder, picks up new and changed notes, and answers
Claude Code. It only reads your files. It runs on your machine, and so does
[Ollama](https://ollama.com), which prepares the notes for search. The notes a question finds
do go to Claude, as part of your conversation.

## 1. What you need

- [uv](https://docs.astral.sh/uv/), to install the engine. The engine needs Python 3.11 or
  newer; uv fetches one if you have none.
- [Docker](https://docs.docker.com/get-docker/), for PostgreSQL 16 with pgvector.
- Ollama, running, with one model: `ollama pull qwen3-embedding:0.6b`
- [Claude Code](https://code.claude.com/docs), or another agent that speaks MCP over HTTP.

## 2. Install

Make a folder for the setup, outside your notes:

```bash
mkdir ~/my-kb && cd ~/my-kb
uv venv --python 3.13
source .venv/bin/activate
uv pip install "ego-os[graph,server] @ git+https://github.com/XxMorganxX/ego-sdk.git#subdirectory=KB_SDK"
```

Use uv here, not pip: the [SDK quickstart](sdk-quickstart.md#1-install) says why, and which
licenses the two extras bring.

## 3. Start the database

Put a password of letters and digits in place of `<password>`, the same one in both lines:

```bash
docker run -d --name kb-db -e POSTGRES_PASSWORD='<password>' -e POSTGRES_DB=kb -p 127.0.0.1:5432:5432 pgvector/pgvector:pg16
export KB_DATABASE_URL='postgresql://postgres:<password>@127.0.0.1:5432/kb'
```

If port 5432 is taken, change the first `5432` of the `docker` line and the one in the URL.
`docker stop kb-db` and `docker start kb-db` keep the data; `docker rm` deletes it.

## 4. Set it up and start it

Put your folder in place of `~/Notes`:

```bash
kb init --notes ~/Notes --llm none --embed ollama
kb serve
```

`kb init` writes `kb.toml` and `inference.toml` and prints the commands that come next. A note
about Ollama, if there is one, ends with the command that fixes it. If port 3000 is taken, add
`--port` and a free number. `kb serve` creates its tables, reads the notes, and then looks at
the folder every 20 seconds until you press Ctrl-C.

## 5. Connect Claude Code and ask

In another terminal, run the last line `kb init` printed:

```bash
claude mcp add --transport http kb http://127.0.0.1:3000/mcp
```

That connects Claude Code in the folder you run it in; with `--scope user` added, in every
folder. Start `claude` there. Say you have this note:

```markdown
# Bicycle

The rear tyre went flat again. A new inner tube fixed it.
```

This question finds it, although they have no word in common:

> Search my knowledge base: why does my bike keep getting punctures?

## 6. When something does not work

`kb doctor` checks each part and changes nothing. In a new terminal, first repeat the
`export` line, `cd ~/my-kb` and `source .venv/bin/activate`. When all is well it prints:

```text
passed   config        /Users/you/my-kb/kb.toml
passed   database      the database KB_DATABASE_URL names answers
passed   extensions    ltree, vector, pg_trgm are installed
passed   migrations    schema "kb" is current
passed   notes folder  /Users/you/Notes
passed   embedder      http://127.0.0.1:11434/v1/embeddings embeds with qwen3-embedding:0.6b, 1024 wide; the database's vectors are its own
passed   MCP listener  an ego-OS engine answers at http://127.0.0.1:3000/mcp
```

A `failed` line says what is wrong and what to do. `skipped` is a part that is switched off,
not built yet, or waiting for one that failed.

**A note that is not found.** A file or folder whose name has no letter from A to Z and no
digit in it, such as `笔记.md`, is skipped, and so is the second of two files whose names
differ only in spaces or punctuation (`A b.md` and `A-b.md`). `kb sync notes` reads the folder
once and lists every file it skipped. Give those another name.

**A deleted note that is still found.** As long as the folder holds a name such as `笔记.md`,
or a file that cannot be read, **nothing is removed** from the database: a note you delete or
move, or one from the folder you used before, stays there. Rename that file, or make it
readable, and the next look at the folder removes what is gone.

## 7. Change your mind

Stop `kb serve`, run `kb init --update`, and start it again. It changes what its options say
and keeps the rest of `kb.toml`, your own additions included:

```bash
kb init --update --notes ~/OtherNotes
kb init --update --llm claude-code
```

The first reads another folder instead, and the old folder's notes leave the database, unless
the new one holds a file because of which
[nothing is removed](#6-when-something-does-not-work). The second adds entities and concepts:
the people, projects and ideas in your notes. It sends note text to Claude on
[your Claude Code login](sdk-quickstart.md#your-claude-code-login), which is for your own notes
only. Each note can cost up to five calls, plus follow-on calls.

**Another embedding model** (`--update --embed-model`) **needs a new database**, because the
vectors of two models cannot be mixed. Name an empty one in `KB_DATABASE_URL`, and `kb serve`
reads the notes into it again.

**Moved notes.** `kb init` writes `stamp = false` under `[source.options]` in `kb.toml`, so
your files are never written to. A note is then known by its path, and one you move is removed
(with the same exception) and stored as a new one. Change it to `stamp = true` and every note gets an `id:` line at its
top, by which a moved note stays the same note.

More: [every command and option](../../KB_SDK/README.md#the-kb-command),
[running it day to day](../operations.md), [what each level
adds](sdk-quickstart.md#three-levels), [other embedders](recipes/remote-embedder.md) and
[moving your data to another install](recipes/portable-export.md).
