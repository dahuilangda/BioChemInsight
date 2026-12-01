# Deployment

On a fresh host, provision the broker volume and the task database before starting
the application.

```sh
docker volume create biocheminsight_redis_data
docker compose run --build --rm --no-deps --entrypoint python web -m frontend.backend.task_storage_setup --initialize
```

On an existing host, inspect the broker mount before upgrading. Set
`BIOCHEMINSIGHT_REDIS_VOLUME` to the existing volume name if it differs from
`biocheminsight_redis_data`. Compose preserves the external volume during teardown.

## Task storage migration

Stop the web and dispatcher services to close submissions and stop claims. Let
claimed jobs finish before stopping the worker. Waiting jobs can stay paused.
Back up the existing data and run the migration with the previous Redis registry
available. The migration checks the source queue, record integrity, and foreign
keys before publishing the database. It refuses to replace an existing database.

```sh
docker compose run --rm --no-deps --entrypoint python web -m frontend.backend.task_storage_setup --migrate
docker compose up -d web worker dispatcher
```

Verify Jobs, existing task links, and agent ownership before reopening traffic.
The source registry stays intact for audit. After accepting writes to the new
database, preserve those writes when restoring or rolling back a deployment.

## Backups

The database lives at `frontend/backend/data/state/tasks.sqlite3`. Keep it on
local storage shared by the web, dispatcher, and worker on the same host. For a
live database, use the SQLite backup API. For a recoverable workspace, back up
the database and the mounted `frontend/backend/data`, `data`, and `output`
directories off-host in the same maintenance window. Verify recovery on an
isolated instance.
