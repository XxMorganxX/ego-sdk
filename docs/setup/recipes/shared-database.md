# Recipe: the engine in a schema of its own (optional)

The engine can keep every table it owns in one schema of its own, named by
`[database] schema` in `kb.toml` (`kb` when the key is left out). That schema can live in
a database the engine has to itself, or in a database a host application already uses: the
engine then works beside the host's tables without creating, reading or changing any of
them. This recipe sets that up with a dedicated database role.

An install that already has its tables in `public` does not need this recipe. It keeps
`schema = "public"`, and nothing about it changes. Existing databases are never moved to
another schema.

## 1. Create the role, the schema and the extensions

An administrator of the target database runs this once, connected to that database. Change
the role name if you like, and replace `change-me` with a real password.

<!-- role-and-schema -->
```sql
CREATE ROLE kb_engine LOGIN PASSWORD 'change-me' NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
CREATE SCHEMA kb AUTHORIZATION kb_engine;
CREATE EXTENSION IF NOT EXISTS ltree SCHEMA public;
CREATE EXTENSION IF NOT EXISTS vector SCHEMA public;
CREATE EXTENSION IF NOT EXISTS pg_trgm SCHEMA public;
GRANT USAGE ON SCHEMA public TO kb_engine;
```

- The role owns the schema `kb` and nothing else. It is granted nothing on the host's
  tables, which is what lets the engine start (see [What a refusal means](#what-a-refusal-means)).
- The three extensions are installed outside the engine's schema. `vector` is not a
  trusted extension, so only a superuser can create it; `ltree` and `pg_trgm` can be
  created by any role that holds `CREATE` on the database.
- `USAGE` on `public` lets the role use the extensions' types and operators. It gives no
  access to any table there.

If the database does not let every role connect, also run
`GRANT CONNECT ON DATABASE app TO kb_engine;` with your database's name.

## 2. Point the engine at it

In the `kb.toml` that `KB_CONFIG` names:

```toml
[database]
url    = { env = "KB_DATABASE_URL" }
schema = "kb"
mode   = "integrated"
```

and, in the environment of every engine process, the dedicated role's URL:

```
KB_DATABASE_URL=postgresql://kb_engine:<password>@db.example.com:5432/app
```

The engine sets its schema for the life of each connection, so it must connect to Postgres
directly or through a pooler in session mode; a pooler in transaction mode gives a later
transaction a connection without that setting, and the engine then fails with "relation
does not exist" or "permission denied" errors.

Keep the URL in `KB_DATABASE_URL`: the one-shot commands (`kb-mcp-sync`,
`kb-embed-backfill` and the others) take the schema and the mode from the `kb.toml` that
`KB_CONFIG` names, but the URL from that variable.

Every engine process must carry `KB_CONFIG` as well as the URL: the daemons, each
one-shot command run from a shell, and `kb-mcp` wherever it is launched, including the
launch entry of an MCP client that starts it with an environment block of its own. The
two travel in different variables, and a process that has the URL without `KB_CONFIG`
runs as an install in `public`. Once the engine's tables exist in `kb`, such a process
refuses to migrate and names that schema (see
[What a refusal means](#what-a-refusal-means)). Nothing can warn it before they exist, so
start the first process with `KB_CONFIG` set.

## 3. Start it

`python -m kb_core.config check kb.toml` validates the file without connecting. The first
engine process to start then creates the engine's tables in `kb`. A database the engine
cannot start in is refused before any table is created, with the fix in the message.

**If your team has its own migration process.** By default every engine process applies
the engine's pending migrations as it starts, the first start and every upgrade
included. In a database that others administer you may want that to be a step somebody
runs on purpose. Add one key:

```toml
[database]
url     = { env = "KB_DATABASE_URL" }
schema  = "kb"
mode    = "integrated"
migrate = "manual"
```

Then no engine process changes the schema. Each refuses to start while `kb` lacks a
migration, with one line that names every missing version, and the migrations are applied
by the `kb migrate` command of the `ego-os` package (`kb migrate --list` shows them
first). That includes the first start: on a database that holds no engine tables yet,
`kb migrate` is what creates them. The engine's migrations still touch nothing outside
its schema, are forward-only, and are recorded in `kb.schema_migrations`, never in a
`schema_migrations` table of your own. As with the schema, a process that is started
without `KB_CONFIG` does not know the setting. Which commands refuse, which keep working
so that a backup can be taken first, and how to go back to an earlier version are in
[Migrations](../../operations.md#migrations) in the operator guide.

## `managed` and `integrated`

`[database] mode` says who installs what. Both modes stop before any migration runs when
something is missing that they may not create.

| `mode` | What the engine creates | What it leaves to an administrator |
|---|---|---|
| `managed` | Its schema, and a missing extension, if its role is allowed to (`vector` needs a superuser). The extension goes in `public`, or beside the installed ones when those share another schema. | Whatever its role may not create. It stops with the SQL to run. |
| `integrated` | Only its schema, if its role is allowed to. | Every extension. A missing one stops it with the SQL to run. |

Use `managed` for a database the engine has to itself, and `integrated` for a database
someone else administers, as in this recipe. `integrated` never creates an extension, with
`schema = "public"` too.

## What a refusal means

The message is the problem on the first line and the fix after it. It never contains the
database URL.

**"The engine in schema "kb" needs the extension ..."** One of `ltree`, `vector` and
`pg_trgm` is not installed, and the engine either may not create it (`integrated`) or
tried and was not allowed to (`managed`). An administrator runs the `CREATE EXTENSION`
statements the message lists. They name `public`, unless the extensions that are
installed share another schema (the `kb_ext` of the alternative below): then they name
that schema, so the missing one lands beside the others.

**"This database already holds an engine install in schema "public" ..."** The database
has the engine's tables in `public` from an earlier install, and the config names another
schema. Set `schema = "public"` under `[database]`. Existing databases are never moved,
and the engine will not start a second, empty install beside the first.

**"This database already holds an engine install in schema "kb" ... and this process was
started as an install in "public" ..."** The mirror image: the engine lives in `kb`, and
this process was started without `KB_CONFIG`, so it took itself for an install in
`public` and was about to create every table a second time there. Nothing was created.
Start the process with `KB_CONFIG` naming the `kb.toml` whose `[database] schema` is the
one in the message.

**"This database already holds an engine install in schema "kb" ... and this process was
configured for schema ..."** The same, for a `kb.toml` that names another schema than the
one the engine lives in. Nothing was created. Set `schema` under `[database]` to the one in
the message; the engine never moves or copies an install.

**"This database holds two engine installs ..."** Both `public` and the configured schema
hold the engine's tables. The usual cause is a process that was started without
`KB_CONFIG`, as a role that cannot see into the engine's schema and so was not stopped by
the refusal above, and that built an empty copy in `public`. Do not switch `schema` to
`public` to make the message go away: that would move the install onto the copy, and the
data in `kb` would look lost. Count the rows of `public.nodes` and of `kb.nodes` to see
which install is the real one, give every process `KB_CONFIG`, and have an administrator
drop the tables of the other. The engine never drops an install.

**"The search path of an engine in schema "kb" would also reach relations ..."** The
engine names its tables without a schema, so a name its own schema does not have is looked
up in the schema the extensions live in. The role you connected as owns tables or views
there, or was granted something on them, directly or through a grant to `PUBLIC`, so such
a lookup could silently land on a host table. The message names up to five of them.
Connect as the dedicated role of step 1, which holds nothing on them. If the host's grants
reach every role, put the extensions in a schema of their own instead:

```sql
CREATE SCHEMA kb_ext;
CREATE EXTENSION IF NOT EXISTS ltree SCHEMA kb_ext;
CREATE EXTENSION IF NOT EXISTS vector SCHEMA kb_ext;
CREATE EXTENSION IF NOT EXISTS pg_trgm SCHEMA kb_ext;
GRANT USAGE ON SCHEMA kb_ext TO kb_engine;
```

That only places an extension the database does not have yet. One the host already uses
would have to be moved with `ALTER EXTENSION ... SET SCHEMA kb_ext`, which changes how the
host's own unqualified names for its types and operators resolve; agree that with the
host's owner first.

A superuser owns everything, so a superuser is refused in any database that holds other
tables. That is by design: use the dedicated role.

**"The engine schema "kb" does not exist and the role ..."** The schema is missing and the
role may not create one in this database. An administrator runs the `CREATE SCHEMA ...
AUTHORIZATION ...` statement the message gives.

**"The role this engine connects as has no USAGE on schema ..."** The engine's schema, or
the schema the extensions live in (`kb_ext` in the alternative above), exists but the role
may not use it, so nothing in it would resolve. An administrator runs the `GRANT`
statements the message gives.

**"This connection is not on the search path of the engine schema ..."** Only a program
that embeds the engine sees this one: it handed the engine a connection or a pool that it
opened itself. Let `Engine.open` open the pool, or open the connection with
`kb_core.db.connect(..., schema="kb")`.

A pool or a connection of your own that you did put on the engine's path is still checked
like one the engine opens: every refusal above applies to it, and it is never
reconfigured. Two more are about the path you gave it, and each names the path to use:

- **"This connection is on the engine schema "kb" but does not search schema ..."** The
  path has to name the schema the extensions live in as well (`kb, public` after step 1),
  or a `vector` column and an `ltree` operator do not resolve.
- **"This connection was put on the engine schema "kb" by its owner, and its search path
  also names ..."** The path names a further schema, your application's own or `public`,
  in which the role owns tables or was granted something on them. Leave every such schema
  off the path of the connections the engine uses; your application can keep them on its
  own.

The check looks at one connection of the pool when the engine opens, and at the connection
that migrates, so give every connection of that pool the same path. A connection you hand
the engine must also hold no temporary table named like one of the engine's (`nodes`,
`edges` and the rest): Postgres looks in a session's temporary tables before its search
path, and the check does not look there.

Where a refusal shows:

- The daemons, the one-shot commands and `kb-mcp` stop at start with it as their error.
- The dashboard API opens the engine on the first request, and answers that request, and
  each one after it, with the error. A `kb.toml` that does not load is different. With no
  enabled tenant in the registry it stops the dashboard API at start, with one line that
  begins `refusing to start the dashboard API:`. With one, the API starts for the tenants,
  which never read the owner's `kb.toml`, says so in one line, and answers every owner
  request with a 503 that gives the reason.
- `kb-healthcheck` reports it as a problem that starts `healthcheck probe error:`.

## What the engine never does there

It never creates, reads, alters, dumps or drops anything outside its schema. Its
migrations, its backup and its restore are all confined to `kb`, and the dashboard's table
browser shows only that schema.

Two commands would step outside that promise, so with `mode = "integrated"` they refuse:
`kb-tenant create` and `kb-tenant create-db` exit with one line naming `database.mode`,
before they read the tenant registry or send any statement. Elsewhere they revoke `CONNECT`
on the owner's database from `PUBLIC` before they create a tenant's, so that no tenant
role can open it. In a shared database that is the host application's database, and every
host role that connects through that default grant would be locked out. There is no flag
that overrides the refusal: hosting other people's data needs an engine with a database of
its own.

## Backup and restore

`kb-backup run` reads the schema from the `kb.toml` that `KB_CONFIG` names and dumps only
that schema. The host's tables are not in the archive, and backing them up stays the
host's business.

Restore with the dedicated role's URL, and say which schema you expect:

```bash
kb-backup restore <file> --into <the engine role's URL> --identity <key file> --schema kb
```

`--schema kb` makes the command refuse, before it writes anything, an archive that is not
exactly that schema: a whole-database archive pointed at a shared database by mistake, for
instance. Three more things hold for such a restore:

- The target must pass the same start-up check as the engine, so a refusal above stops a
  restore too, with the database untouched.
- Restore into a database whose extensions live in the same schema as when the dump was
  taken. The archive holds no extension, and its columns name the extension types by that
  schema.
- The schema itself is never dropped: the engine's tables are replaced one by one inside
  it, because the dedicated role could not create the schema again.

The rest of the procedure is in [`docs/ops/backup-restore.md`](../../ops/backup-restore.md).

## One engine per database

One engine per database: notification channels and advisory locks are database-wide, so
two engines in one database, each in its own schema, are not supported. Give a second
engine a database of its own.
