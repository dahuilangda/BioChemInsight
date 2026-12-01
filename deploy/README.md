# Deployment

On a fresh host, create the external volume before starting Compose.

```sh
docker volume create biocheminsight_redis_data
```

On an existing host, inspect the Redis mount before upgrading. Set
`BIOCHEMINSIGHT_REDIS_VOLUME` to the existing volume name if it differs from
`biocheminsight_redis_data`. Compose preserves the external volume during teardown.

Back up the Redis state and the mounted `frontend/backend/data`, `data`, and
`output` directories off-host from the same maintenance window. Verify recovery
on an isolated instance.
