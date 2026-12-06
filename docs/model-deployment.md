# Model deployment

## Primary structure recognizer

The document worker reads the fine-tuned MolNexTR checkpoint from
`STRUCTURE_RECOGNITION_CHECKPOINT`. The Compose default is
`/app/data/models/structure-recognition.pth`, mapped from `data/models` in the checkout.
The [inference release](https://huggingface.co/dahuilangda/BioChemInsight-MolNexTR)
includes download instructions and SHA-256 checksums. The checkpoint takes a
structure crop as input. Page detection, cropping and linking results to source
evidence are handled by the document pipeline.

A candidate checkpoint is validated before it replaces the served file. The
served weights read printed Markush variables and abbreviations as wildcards.
A recognizer built without a model path falls back to `models/molnextr_best.pth`,
the public release, not to the served checkpoint.

## Structure API

The `harness-api` service runs `services/structure_api.py` from the image built
by `Dockerfile.harness`. It detects structures with MolDetv2 and sends each crop
to the web service at `STRUCTURE_RECOGNITION_URL`, so the document worker and the
API share one recognizer. Without that URL the API reports
`recognition_unavailable`.

`docker-compose.override.yml` and `.env` are local deployment configuration and
are not tracked. Validate the merged configuration with:

```sh
docker compose config --quiet
```

`/healthz` reports process readiness; it does not establish recognition accuracy.

## Vision proxy

For deployments that share a vision proxy, set `VISION_MODEL_CONCURRENCY` in the environment used by both Compose commands to the number of simultaneous requests the upstream can handle. The application workers and proxy use this value. `VISION_MAX_CONCURRENT_REQUESTS` overrides the proxy limit independently. The proxy defaults to one and reports its configured capacity and current request count at `/healthz`.
