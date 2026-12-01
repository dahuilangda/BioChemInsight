# Model deployment

## Primary structure recognizer

The document worker reads the fine-tuned MolNexTR checkpoint from
`STRUCTURE_RECOGNITION_CHECKPOINT`. The Compose default is
`/app/data/models/structure-recognition.pth`, mapped from `data/models` in the checkout.
The [inference release](https://huggingface.co/dahuilangda/BioChemInsight-MolNexTR)
includes download instructions and SHA-256 checksums. The checkpoint takes a
structure crop as input. Page detection, cropping and linking results to source
evidence are handled by the document pipeline.

## MolSight artifact

The inference services read the model release from `/models/molsight`. The directory contains `model.pth`, `artifact.json` and `vocabulary.json`. Configure its host location with `MOLSIGHT_MODEL_DIR` in `.env`.

Store releases under `models/molsight/<sha256-prefix>/`, using the checkpoint's SHA-256 digest. Keep each release immutable. The current release is `491c648a203c`, with checkpoint digest `491c648a203c6ebdf90911dfe0716effbcf5bd1796a985ef28391351d432041e`.

All three inference consumers mount the repository's `training` directory at `/app/training`. The artifact records the required inference source digests; the worker checks these, the vocabulary and checkpoint before loading. Do not replace the training directory with an unrelated Git worktree.

The local Compose override runs the inference interpreter at `/opt/molsight/bin/python`. `MOLSIGHT_RUNTIME_DIR` identifies that virtual environment on the host. `MOLSIGHT_PYTHON_HOME` identifies its base Python installation and is mounted at its original absolute path because virtual environment executables may reference it. These host locations belong in `.env`, not model code. The standalone harness image uses its own `/opt/venv` interpreter.

`docker-compose.override.yml` and `.env` are local deployment configuration. The base Compose file and `Dockerfile.harness` use the same model directory and worker. The image copies only the inference source packages; weights are mounted separately.

Validation:

```sh
docker compose config --quiet
python -m unittest discover -s frontend/tests -p deployment_test.py
```

The API response's `model` field reports the actual model digest, artifact path, recognition branch and input digest. `/healthz` reports process readiness and configured checkpoint location; it does not establish recognition accuracy.

Set `MOLSIGHT_RECOVER_CARBON_HYDROGEN=1` to enable the optional visible-peptide recovery in Harness. The worker tries the declared resolutions first and uses a repaired candidate only if they yield no strictly assembled graph. Under the peptide routing policy, a complete autoregressive result must agree with the repaired candidate's connectivity before the worker can select the visible result. Selected repairs are reported as `chemical_repair_applied`.

Historical experiment reports retain their original artifact names and paths for traceability. They are not deployment settings.

## Vision proxy

For deployments that share a vision proxy, set `VISION_MODEL_CONCURRENCY` in the environment used by both Compose commands to the number of simultaneous requests the upstream can handle. The application workers and proxy use this value. `VISION_MAX_CONCURRENT_REQUESTS` overrides the proxy limit independently. The proxy defaults to one and reports its configured capacity and current request count at `/healthz`.
