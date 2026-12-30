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

## Backups

The database lives at `frontend/backend/data/state/tasks.sqlite3`. Keep it on
local storage shared by the web, dispatcher, and worker on the same host. The
web service writes a daily `VACUUM INTO` copy under
`frontend/backend/data/state/backups` and keeps the last seven; copy that
directory off-host. For a recoverable workspace, back up the database and the
mounted `frontend/backend/data`, `data`, and `output` directories off-host in
the same maintenance window. Verify recovery on an isolated instance.
