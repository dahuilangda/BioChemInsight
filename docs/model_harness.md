# Model harness

Assay reconciliation uses model decisions with candidate IDs and source line references. The parser accepts a complete validated response or raises an error. It does not rewrite names, accept partial decisions, substitute results, or apply endpoint patterns.

## Layout

| Path | Responsibility |
| --- | --- |
| `utils/assay_reconciliation.py` | Candidate references, source references, response validation |
| `utils/model_harness.py` | Retries, circuit state, call audit |
| `utils/extraction_metrics.py` | Completeness and structure scoring |

## Contract

Each candidate receives one action:

- `keep`: retain the candidate and reference its own ID.
- `merge`: reference another candidate with an explicit `keep` decision.
- `exclude`: provide a source-based exclusion reason and a null canonical ID.

Every action requires evidence with `source_id`, `line_start`, and `line_end`. Line numbers are 1-based and inclusive. The prompt allocates a character budget across pages and includes complete lines with their original numbers. Each source entry records its omitted line count. The parser checks IDs, coverage, action consistency, confidence, and whether each cited line was included in the prompt. Included source text preserves PDF line breaks and whitespace.

Missing evidence produces `ModelEvidenceError`. Invalid output produces `ModelContractError`. Neither produces replacement results. Semantic judgments remain model decisions; reference validation does not establish scientific accuracy.

The provider receives a request-specific JSON Schema. Unsupported structured output fails explicitly. There is no automatic switch to unstructured output. Structured responses reach the parser unchanged; JSON wrappers, duplicate keys, and non-finite constants are rejected.

## Calls and audit

The harness owns retries; SDK retries are disabled. Contract retries include validation feedback. A call that times out in transport is asked once more, and that re-ask does not spend the contract attempts. Authentication, quota, context-size, and other permanent provider errors stop immediately, as does a call that exceeded its deadline or its capacity. Missing source evidence is terminal.

Queueing and execution share the outer timeout. Timed-out workers retain their concurrency slot until they exit. Circuit recovery admits one probe per process. In Compose, vision calls share slots by provider URL across processes on the same host. The provider's retry interval applies within the call's retry budget.

Audit records include a call ID, actual attempt count, provider identity, usage, and a response hash. Response files use owner-only permissions and a 1 MiB limit. Truncation is recorded. Audit I/O errors are logged without replaying model calls. Response files are stored beside the audit; the current results ZIP does not include them.

## Staged tasks

`utils/model_steps.py` runs a model task over a list of items in steps. Steps are planned from the item count and from a prompt budget measured on the rendered step, so a request carries only the context of its own items. Steps run concurrently, in rounds while the coding agent holds the answers, and merge in item order. Every item is covered exactly once or the task fails; no partial result is saved.

A step that reaches a provider output limit is split in half and both halves run again, up to three times. A single item that still reaches the limit fails. A provider error that reports an incomplete structured output is classified as an output limit and is not retried unchanged.

## Measurement review

The `activity_tables` skill extracts compound measurements, reviews them against the source, revises source-supported errors, and requires a fresh review. It covers omissions, conflicting assignments, unsupported claims, and transcription errors. This atomic skill has not replaced the main pipeline's separate assay reconciliation or visual table reader.

Scientific identity includes identifier namespace, compound, endpoint, target, conditions, unit, and provenance. Display labels do not establish identity. Conditions include stated species and sample matrix. Unknown metadata remains null; a reviewer cannot require facts absent from the source. Printed missingness markers remain records with a null value, without losing the stated column provenance.

Model references contain inclusive line ranges. The host attaches excerpts from the original text, preserving line endings and Unicode spacing. Models select evidence rather than retype it. Reference validity alone does not prove that a scientific claim follows; the review checks support separately.

The measurement reader cites the printed word of each value by its number in the page transcript. A cited word that does not print the value is a contract error returned to the reader; on the last attempt the value is recorded as a misplaced position in the gaps. A relative change such as a fold increase keeps its printed unit and comparator and is not assigned to an assay reported in another unit.

Each read page is then reviewed by a second pass that sees the records without the reader's rationale and judges value, unit, endpoint, target, conditions and subject against the page, quoting spans that are verified against the page text, and lists printed results that no record covers. A page with findings is read once more with the findings as feedback and reviewed afresh. Records still rejected and results still omitted are recorded as gaps.

Each stage allows two contract attempts with validation feedback. The default permits one semantic revision; two are available explicitly. All stages share one monotonic deadline, including retry delays, queueing, SDK timeouts, and response validation. No earlier candidate is returned after a later stage fails. Error details preserve issues, source references, and revision history.

Text generation defaults to 1048576 output tokens; this measurement workflow uses 4096. Reaching a provider output limit is terminal even if the returned text looks like valid JSON. Raw output and available usage remain in the audit. Local queue expiry is a capacity error and does not count against provider health. Expired callers cannot open the provider circuit.

Model clients bind the configured proxy per URL scheme. Empty proxy configuration means direct transport; ambient proxy variables are not inherited. Requests do not mutate process proxy variables or change routes after failures.

## Source questions

Uncertain drafts propose scoped source questions rather than establishing ambiguity.
The host assigns question IDs and retains immutable issue snapshots, response hashes,
and all adjudications. Questions specify affected subjects, endpoint, method, and
reported values. A separate source review must confirm or refute every pending ID
with evidence. Refutation of an uncertain draft requires a complete revision and
another review; it cannot turn an empty draft into an accepted result.

Valid questions survive unrelated contract failures and invalid neighboring questions.
The parser inspects every proposal from a complete JSON response, records independently
valid concerns, then rejects any contract errors. It never salvages malformed JSON.
Contract retries refresh both the question list and request schema. Scientific fields
do not share the question-ID enum. Confirmed conflicts stop the workflow; unresolved
questions cannot disappear through repair or revision.

The reviewer checks typed fields independently of display labels and evidence excerpts.
Missing comparison context remains a failure.

The final deadline check also covers audit and circuit bookkeeping before returning
from the shared harness. Audit delay cannot yield a late successful return or count as
a model service failure.
