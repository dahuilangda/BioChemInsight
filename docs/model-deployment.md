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

The fragment attachment expert stays off until
`MOLNEXTR_FRAGMENT_ATTACHMENT_CHECKPOINT` names a checkpoint. Its runtime is
loaded from `training/molnextr_markush/tools`, which neither image contains and
the Compose services do not mount, so the expert cannot be enabled in the
Compose deployment as it stands. A configured expert that cannot be loaded
fails the page instead of being skipped.

## Decode confidence

`STRUCTURE_RECOGNITION_CONFIDENCE_HEAD` names a confidence head for the served
checkpoint. The head is a small JSON model bound to the checkpoint by SHA-256,
so a head fitted for another checkpoint fails the load instead of scoring
against it. It needs the base graph decoder and is not available with a Markush
or MoE decoder.

With a head loaded, each prediction carries `confidence`, the estimated
probability that the decoded structure is exactly right. The estimate is read
from the token and graph statistics of the decode. A decode that keeps a printed
label, a Markush variable or an abbreviation, is scored by its own network: a
label read with confidence is far more often wrong than an atom read with
confidence. Under the head's review threshold the page is decoded again from a
rotated copy per view angle, and the readings are combined: readings that agree
with the page raise the estimate, readings that disagree lower it. A structure
that fails to decode gets `confidence` 0. Without a head, `confidence` stays
the smaller of the mean atom score and the mean bond score.

Each rotated reading costs one more decode of a reviewed page. A head is fitted
with `training/molnextr_markush/tools/train_decode_confidence.py`, from
recordings of pages the checkpoint was not trained on. The tool records and
fits in separate steps, so a fit can be repeated without decoding again. Pages
are recorded one per decoder call, as the served decoder reads them: pages that
share a call are not read exactly as they are alone, and the fit refuses such
recordings.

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

## Sequence page detection

Under the deployment provider, sequence page detection asks the vision model for
one page per request, rendered as a single labelled thumbnail, and reads a closed
`evidence` vocabulary instead of free text. The page requests run concurrently on
every vision slot except one, or one after another with a single slot. The
spare slot serves the structure and assay detection stages that run beside it.
A document costs one call per PDF page, and a detection or review request that
times out is asked once more before the stage fails.

The agent provider keeps multi-page sheets so that reviewers answer fewer panels.

## Vision proxy

For deployments that share a vision proxy, set `VISION_MODEL_CONCURRENCY` in the environment used by both Compose commands to the number of simultaneous requests the upstream can handle. The application workers and proxy use this value. `VISION_MAX_CONCURRENT_REQUESTS` overrides the proxy limit independently. The proxy defaults to one and reports its configured capacity and current request count at `/healthz`.
