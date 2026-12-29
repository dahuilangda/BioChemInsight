# Model deployment

## Primary structure recognizer

The document worker reads the fine-tuned MolNexTR checkpoint from
`STRUCTURE_RECOGNITION_CHECKPOINT`. The Compose default is
`/app/data/models/structure-recognition.pth`, mapped from `data/models` in the checkout.
The [release](https://huggingface.co/dahuilangda/BioChemInsight-MolNexTR)
includes download instructions and SHA-256 checksums. The released checkpoint is
the file as saved by the trainer; the recognizer uses only the model arguments,
the encoder and the decoder from it. The checkpoint takes a structure crop as
input. Page detection, cropping and linking results to source evidence are
handled by the document pipeline.

The served weights read printed labels as drawn: a Markush variable or R group
stays a labelled attachment point with its position and its text, a fixed
abbreviation is expanded by the inference code, and an attachment mark without
text becomes an anonymous attachment point. A single letter that is also an
element symbol, such as W or V, is read as a variable inside an organic
framework and as the element when it carries a charge, a halogen, a double
bond to oxygen or sulfur, or more than three bonds.
Without `STRUCTURE_RECOGNITION_CHECKPOINT`, the recognizer loads
`models/molnextr_best.pth`, the public release.

The fragment attachment expert stays off until
`MOLNEXTR_FRAGMENT_ATTACHMENT_CHECKPOINT` names a checkpoint. Its runtime is
`utils/MolNexTR/fragment_attachment.py`, which the web image contains. The
checkpoint names the frozen encoder it was trained with, and
`MOLNEXTR_FRAGMENT_ATTACHMENT_BASE_CHECKPOINT` overrides that path. A
configured expert that cannot be loaded fails the decode of every segment that
needs it, instead of being skipped.

A checkpoint that carries long-graph heads decodes each crop in one of two
ways, chosen by the atom count the density head predicts for the crop. Below the
checkpoint's `long_graph_min_atoms` the heads are not run and the decode is the
base decoder's, token for token. From that count up the heads take part in the
decode; when a graph of at most 128 atoms read with the heads does not convert,
the crop is decoded once more without them, and that reading is kept when it
converts. Such a prediction carries `decoder_fallback` `base`. A graph of more
than 128 atoms that does not convert, or that falls
apart, is returned as `draft_molblock`, written from the decoded atoms and bonds
in the orientation of the crop, so the structure can be corrected by hand
instead of being lost. A decode that reads a symbol which is not an atom, or
that stops without an end token, gets the same draft: the bonds the bond head
reads between its atoms are kept, and the unreadable text stays on its atom as
a label. A graph that RDKit cannot write gives no draft.

## Decode confidence

`STRUCTURE_RECOGNITION_CONFIDENCE_HEAD` names a confidence head for the served
checkpoint. Compose takes the value from `.env`. The path is read inside the
container, for example `/app/data/models/decode-confidence.json`. The
variable is fixed when the containers are created, so a change takes effect
after `web` and `worker` are both recreated. The release carries the head
fitted for the released checkpoint as `decode-confidence.json`.

The head is a small JSON model bound to the checkpoint by SHA-256, so a head
fitted for another checkpoint fails the load instead of scoring against it. It
needs the base graph decoder and is not available with a Markush or MoE
decoder.

With a head loaded, each prediction carries `confidence`, the estimated
probability that the decoded structure is exactly right. The estimate is read
from the token and graph statistics of the decode. A decode that keeps a printed
label, a Markush variable or an abbreviation is scored by its own network. A
structure that fails to decode gets `confidence` 0. Without a head,
`confidence` stays the smaller of the mean atom score and the mean bond score.

Below the head's review threshold the crop is decoded again at each view angle,
and the estimate also weighs whether each reading matches the first. When the
rotated readings agree with each other and not with the crop, and the
confidence after that weighing is under the head's replacement threshold, the
first rotated reading replaces the crop's reading: its atoms are rotated back
into the crop's orientation and its graph is converted again. The prediction
then carries `view_replacement` with the view angle and `converted`, and
`confidence` is the head's replacement confidence, the share of replaced
readings that were right on the recordings the head was fitted on. When the
second conversion fails or reads differently, the rotated reading's own SMILES
and molfile are kept, in the rotated orientation, and `converted` is false. The rule is stored in the head as
`view_replacement`; a head fitted without it replaces nothing. The atoms of a
replaced reading are placed approximately: the decoder positions atoms in a
box of their own, so rotating that box back only roughly follows the crop.
`decode_statistics`, `atom_sets` and `predicted_molfile` describe the replaced
reading.

A graph of more than 128 atoms is not read again from rotated copies: each
reading would cost two more long decodes. Its `confidence` is the first
estimate passed through the head's `long_graph` map when the head carries one,
a logistic function of the estimate's logit and the atom count; a head without
the map leaves the estimate as it is.

Each rotated reading costs one more decode of a reviewed crop. A head is fitted
with `training/molnextr_markush/tools/train_decode_confidence.py`, from
recordings of crops the checkpoint was not trained on. The tool records and
fits in separate steps, so a fit can be repeated without decoding again. Crops
are recorded one per decoder call, as the served decoder reads them: crops that
share a call are not read exactly as they are alone, and the fit refuses such
recordings. The fit takes the replacement threshold from a fixed set by the net
gain on the training recordings and stores no rule when no threshold gains.

## Structure API

The `harness-api` service runs `services/structure_api.py` from the image built
by `Dockerfile.harness`. It detects structures with MolDetv2 and sends each crop
to the web service at `STRUCTURE_RECOGNITION_URL`, which recognizes it with the
configured checkpoint. Without that URL the API reports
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
