# ForgeMesh

ForgeMesh runs inference through Ollama on `127.0.0.1:11434` with approved local Qwen models. It uses no paid LLM APIs.

## Local setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download). From the ForgeMesh directory, create the Python 3.12 environment using the project lockfile.

```sh
uv python install 3.12
uv sync --locked
```

If Ollama is already running locally, use the existing server. Otherwise, start it in a separate terminal and keep it open.

```sh
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
```

In the project terminal, install the default model if `ollama list` does not show `qwen3:4b-instruct`. The initial model download requires a network connection. See the [Ollama Qwen3 model tags](https://ollama.com/library/qwen3/tags).

```sh
ollama pull qwen3:4b-instruct
```

## Verify the setup

```sh
uv run --locked python -m unittest discover -s tests -v
uv run --locked forgemesh doctor
uv run --locked forgemesh ask "Explain REST APIs in two sentences." --json
```

The unit tests use test doubles and can run while Ollama is stopped. `doctor`
prints the effective settings and checks whether Ollama lists the selected model.
The `ask` command exercises real generation. A finished response reports
`"finish_reason": "stop"` and `"complete": true`.

## Configuration

| Environment variable | Default | Accepted values |
| --- | --- | --- |
| `FORGEMESH_MODEL` | `qwen3:4b-instruct` | `qwen3:4b-instruct`, `qwen3:4b`, `qwen3:4b-thinking` |
| `FORGEMESH_TIMEOUT` | `120` | 1–300 seconds per socket operation |
| `FORGEMESH_CONTEXT_SIZE` | `4096` | 1,024–8,192 tokens |
| `FORGEMESH_MAX_OUTPUT_TOKENS` | `256` | 1–2,048 tokens, below the context size |

Both commands accept `--model` to override `FORGEMESH_MODEL`. The selected model
must be installed in local Ollama.

`ask` reserves the output limit inside the context window before sending the
request. Its conservative input estimate uses UTF-8 bytes plus a 32-token
allowance for the current single-message chat template. This can reject some
prompts that the model tokenizer would fit. The `input_tokens` field in a
successful response is the count reported by Ollama.

The CLI exits with `0` on success, `1` on an inference failure, an unavailable
model, or incomplete generation, and `2` on invalid input or configuration.

## Streaming output

```sh
uv run --locked forgemesh ask "Explain how a cache works in three sentences." --stream
```

`--stream` prints each text fragment as Ollama sends it and reports time to first
text with the final usage metrics. Use `--json` on its own for a single JSON
result. Press **Ctrl-C** during generation to close the stream and exit with
status `130`. Text printed before cancellation stays in the terminal.

## Day 003 attention lab

Run the NumPy example to see how one causal attention head mixes earlier value
vectors. The script runs in its own `uv` environment and needs no Ollama server.

```sh
uv run examples/day003_attention.py
uv run examples/day003_attention.py --check
```

## Day 005 quantization lab

```sh
uv run --locked python examples/day005_quantization.py --check
uv run --locked python examples/day005_quantization.py
```

The lab uses the selected local Qwen model and runs the same short prompt at
2,048 and 4,096 context tokens. It prints the model digest, quantization, ideal
four-bit weight size, installed size, and first and warm run snapshots. A `null`
`before` snapshot means the selected model was unloaded. Compare the reported
runner context before interpreting any allocation difference, and check `finish_reason`
before comparing timings. `length` means the request reached the output limit.
`accelerator_bytes` is the accelerator portion of Ollama's reported `model_bytes`.
These are point-in-time allocations. Peak system RAM requires a separate
measurement. [Ollama running models API](https://docs.ollama.com/api/ps)

## Day 006 structured output

```sh
uv run --locked forgemesh ask "Explain what a cache hit means in one sentence." --structured
uv run --locked forgemesh ask "Search the codebase for normalize_email and return at most 3 matches." --structured
```

ForgeMesh sends a JSON schema to Ollama and validates the response with Pydantic
before printing a single JSON object. The object contains either a `finish`
action with a summary or a `tool_call` proposal for `search_code` with a query
and a limit from 1 to 10. The proposal is printed for inspection. Invalid or
incomplete responses exit with status `1` and leave stdout empty.

Use `--structured`, `--json`, or `--stream` separately. `--json` wraps regular
generated text with inference metrics. `--structured` returns the validated
action itself. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

## Day 007 tool calling lab

```sh
uv run --locked python examples/day007_tool_calling.py
uv run --locked python -m unittest discover -s tests -p test_tools.py -v
```

The offline lab uses a scripted model to propose calls for an integer multiplier
and a glossary lookup backed by an in-memory fixture. The registry checks the
tool name, call ID, and arguments before invoking the registered handler. The
observation returns the original call ID so the model can associate it with the
proposal. Each round prints the proposal, observation, and scripted reply.

## Day 008 async inference

```sh
uv run --locked forgemesh ask "Define a cache hit in one short sentence." --async --json
```

`--async` uses HTTPX for buffered text or JSON responses. `FORGEMESH_TIMEOUT`
sets the total HTTP request deadline in this mode, including receipt of the
response body. Synchronous commands use the per-socket timeout described above.
Async transport, HTTP, and response errors use the same CLI error reporting.
A timeout exits with status `1`. Pressing **Ctrl-C** while waiting closes the
local request, prints `ForgeMesh interrupted.`, and exits with status `130`.
Both paths leave stdout empty. The adapter makes a single request per invocation.

## Day 009 model benchmark

```sh
report=$(mktemp /tmp/forgemesh-day009.XXXXXX)
uv run --locked python -m examples.day009_model_benchmark --quick > "$report"
tail -n 1 "$report"
```

The full run, without `--quick`, records three cold measurements, ten warm
measurements, and 20 separate quality prompts. Cold measurements unload the
selected local model first, so run this on an idle Ollama server. Warm measurements
repeat the same prompt with the model resident. The report includes the model
digest, runtime, hardware, prompt suite digest, and task and schema results.
Token statistics remain `null` when Ollama omits them. Peak host RAM requires
separate instrumentation. [Ollama usage metrics](https://docs.ollama.com/api/usage)

## Day 010 CLI milestone

```sh
uv sync --locked
uv run --locked forgemesh --help
uv run --locked python -m unittest discover -s tests -v
uv build --wheel --no-sources
uv run --locked forgemesh doctor --model qwen3:4b-instruct
uv run --locked forgemesh ask "Reply with the single word READY." --model qwen3:4b-instruct --json
```

The Typer entry point handles flags and output, while the application service
receives a model adapter through the `ModelClient` protocol. The GitHub Actions
CLI job runs the unit suite, help check, and wheel build with offline fixtures.
The final two commands check the running local Ollama server and live inference.
If a selected model is missing, `doctor` exits with status `1` and prints the
exact `ollama pull` command for that tag. Use the Day 009 report for the model
digest and runtime manifest. [Typer commands](https://typer.tiangolo.com/tutorial/commands/)

## Day 011 read-only agent architecture

```sh
uv run --locked python examples/day011_agent_architecture.py
uv run --locked python -m unittest discover -s tests -p test_agent.py -v
```

The offline demo uses a scripted model and synthetic source text held in memory.
The application validates each proposal, permits one fixture search, and passes
the recorded observation back to the model before accepting a finish action.
Pass `--unknown-action` to verify rejection with exit status `1` and an empty
action history.

## Day 012 bounded loop

```sh
uv run --locked python examples/day012_bounded_loop.py
uv run --locked python examples/day012_bounded_loop.py --repeat-search --max-steps 4
uv run --locked python -m unittest discover -s tests -p test_agent_budget.py -v
```

The application caps model steps and reserves the final step for a finish
decision. It checks a monotonic deadline between synchronous calls and can cap
the model's reported input and output tokens. A response can arrive after a
limit because the check is cooperative. A late or over-budget proposal is
discarded before dispatch. `--repeat-search --max-steps 4` returns `unresolved`
with `step_budget`, four proposals, three observations, and exit status `1`.

## Day 013 tool registry

```sh
uv run --locked python examples/day013_tool_registry.py
uv run --locked python -m unittest discover -s tests -p test_tools.py -v
```

The offline demo exposes metadata for the allowed search and line-range read
tools: description, schema, and byte limit. Both tools work on a supplied text
fixture. Authorization and argument validation run before dispatch. Results
over the byte limit are rejected before they become observations. Pass
`--deny-read` to verify that a valid read proposal can be denied by the allowlist.

## Day 014 repository snapshot

```sh
uv run --locked python examples/day014_repository_snapshot.py
uv run --locked python -m unittest discover -s tests -p test_repository.py -v
```

The offline demo creates a synthetic Git repository and exports only `src/stats.py`
from its full commit ID. The manifest records the path, size, and SHA-256 of the
exported bytes. The temporary snapshot is removed when the context closes.
Selected paths must be regular tracked UTF-8 files up to 256 KiB. The exporter
rejects dirty worktrees, selected symlinks and submodules, blocked paths, and
repositories with configured external Git clean filters. Pass `--dirty` to see
the synthetic worktree rejection and exit status `1`. [Git tree listing](https://git-scm.com/docs/git-ls-tree) · [Git object reads](https://git-scm.com/docs/git-cat-file)

## Day 015 code search

```sh
uv run --locked python -m examples.day015_code_search
uv run --locked python -m unittest discover -s tests -p test_snapshot_tools.py -v
```

The offline demo lists, reads, and searches the selected snapshot files. Reads
and matches include the source commit, relative path, SHA-256, and inclusive
one-based line range. Literal mode matches substrings. Identifier mode uses word
boundaries, so a query for `total` skips `subtotal`. The registry caps result
counts and bytes. On macOS and Linux, the reader opens paths relative to the
snapshot directory without following symlinks and verifies the file hash before
returning text. Pass `--traversal` to see the rejection and exit status `1`.

## Day 016 patch proposals

```sh
uv run --locked python -m examples.day016_patch_proposals
uv run --locked python -m unittest discover -s tests -p test_patch_proposals.py -v
```

The offline demo produces a unified diff for one approved, existing text file in
the synthetic snapshot. A candidate stores the base commit, source hash, diff
hash, and change counts. ForgeMesh checks the headers and hunk sizes, then runs
`git apply --check` on a temporary copy. The source and snapshot stay unchanged.
Pass `--forbidden-path` to verify rejection with exit status `1`.
[Git patch checks](https://git-scm.com/docs/git-apply#Documentation/git-apply.txt---check)

## Day 017 Git review export

```sh
review_dir=$(mktemp -d /tmp/forgemesh-review.XXXXXX)
uv run --locked python -m examples.day017_git_integration --output "$review_dir/review.zip"
unzip -p "$review_dir/review.zip" manifest.json
unzip -p "$review_dir/review.zip" candidate.patch
```

The offline demo creates a synthetic Git repository and exports a ZIP with the
base manifest and exact reviewed patch. The exporter checks the source commit,
worktree, and reviewed diff hash before publishing the archive. Choose a new
output path outside the source checkout. Pass `--stale-base` or
`--stale-candidate` to exercise rejection with exit status `1`.

## Day 018 isolated executor

```sh
uv sync --locked
uv run --locked python -m examples.day018_isolated_executor
uv run --locked python -m unittest discover -s tests -p test_executor.py -v
```

On macOS, the lab runs a fixed pytest fixture under `sandbox-exec`, with a
scrubbed environment, loopback networking denied, and a writable scratch
directory. It checks access to a synthetic sentinel outside the workspace,
blocks inherited environment variables, and caps collected output at 8 KiB.
`--check-timeout` and `--check-cancel` exercise process-group termination.
`sandbox-exec` is deprecated. This backend is for the checked-in fixtures only.
[macOS sandbox-exec manual](https://keith.github.io/xcode-man-pages/sandbox-exec.1.html)

## Day 019 independent verification

```sh
uv run --locked python -m examples.day019_independent_tests
uv run --locked python -m unittest discover -s tests -p test_verification.py -v
```

On macOS, the lab runs one independent pytest grader against two approved
statistics fixtures. The baseline reproduces the empty-input failure and the
candidate fixes it while preserving the nonempty-input regression check. The
report pins the base commit, diff digest, grader revision, failure IDs, and
captured output digests. `--delete-test` rejects a proposed test removal before
execution. `--candidate-timeout` reports incomplete evidence as `inconclusive`.
[pytest JUnit reports](https://docs.pytest.org/en/stable/how-to/output.html#creating-junitxml-format-files)

## Day 020 single-agent repair

```sh
uv run --locked python -m examples.day020_single_agent_repair
uv run --locked python -m unittest discover -s tests -p test_repair.py -v
```

The macOS demo lets a scripted model search the pinned statistics fixture and
propose a diff. The report includes the cited source, exact diff, independent
baseline and candidate results, and a source checkout integrity check.
`--finish-early` exercises an unresolved run with no patch or test evidence.

## Day 021 repository inventory

```sh
uv run --locked python -m examples.day021_repository_inventory
uv run --locked python -m examples.day021_repository_inventory --previous
uv run --locked python -m unittest discover -s tests -p test_repository_inventory.py -v
```

The offline demo emits a versioned JSON inventory of selected paths at a full
Git commit ID. Each eligible Python, JavaScript, or TypeScript file includes its
relative path, byte size, and SHA-256. The current inventory excludes ignored
and deleted paths, binary blobs, blocked paths, and unsupported extensions.
`--previous` pins the commit before the deletion and includes the older source
file. [Git tree listing](https://git-scm.com/docs/git-ls-tree)

## Day 022 Python AST

```sh
uv run --locked python -m examples.day022_python_ast
uv run --locked python -m unittest discover -s tests -p test_python_ast.py -v
```

The offline demo indexes Python declarations from the same pinned commit and
verified file bytes used by the repository inventory. It reports qualified
function and class names, normalized signatures, decorators, and source spans
with one-based lines and zero-based UTF-8 byte columns. Malformed Python yields
a diagnostic and approximate windows of up to 20 lines. The fixture also
includes TypeScript to exercise the Python-only filter.
[Python AST documentation](https://docs.python.org/3.12/library/ast.html)

## Day 023 Tree-sitter

```sh
uv sync --locked
uv run --locked python -m examples.day023_tree_sitter
uv run --locked python -m unittest discover -s tests -p test_python_tree_sitter.py -v
```

The offline comparison runs the built-in AST and Tree-sitter's Python grammar
over the same pinned files. Compare the four qualified names and source spans
in each report. Tree-sitter preserves the declaration header's original
formatting, including quotes. Malformed Python and an incompatible grammar
produce diagnostics with approximate line windows. The adapter parses each
file from scratch. [Python bindings](https://github.com/tree-sitter/py-tree-sitter)
[Python grammar](https://github.com/tree-sitter/tree-sitter-python)

## Day 024 symbol table

```sh
uv run --locked python -m examples.day024_symbol_table
uv run --locked python -m examples.day024_symbol_table outer --path src/symbols.py
uv run --locked python -m examples.day024_symbol_table Counter.read
uv run --locked python -m unittest discover -s tests -p test_symbol_table.py -v
```

The offline demo resolves exact lexical names from the pinned Tree-sitter
index. Every declaration has a key containing the repository ID, commit,
path, and source span. The default query returns both declarations named
`outer`. Add an exact repository-relative path to narrow the matches.
`Counter.read` shows how to look up a method by its lexical name. The table
returns every match when a name is repeated.

## Day 025 dependency graph

```sh
uv sync --locked
uv run --locked python -m examples.day025_dependency_graph --depth 1
uv run --locked python -m examples.day025_dependency_graph --depth 2
uv run --locked python -m unittest discover -s tests -p test_dependency_graph.py -v
```

The offline demo builds a directed NetworkX graph among approved Python
modules in one pinned snapshot. Edges capture top-level static imports and
syntactic references to uniquely named declarations through imported aliases.
Call edges are heuristic and link to the declaration's symbol key. Traversal
includes the entry module at depth zero, the worker at depth one, and its
utility at depth two. The entry and worker form a cycle. Computed imports
and runtime name binding are outside the static analysis.
[NetworkX directed multigraphs](https://networkx.org/documentation/stable/reference/classes/multidigraph.html)

## Day 026 code chunking

```sh
uv run --locked python -m examples.day026_code_chunking
uv run --locked python -m examples.day026_code_chunking --max-lines 2 --overlap 0
uv run --locked python -m unittest discover -s tests -p test_code_chunking.py -v
```

The offline demo compares overlapping line windows with Python declaration
chunks. Oversized declarations split at statement boundaries where possible
and carry their signature on every piece. Docstrings remain in the source
text, and a statement that exceeds the line budget splits on physical lines.
Malformed Python uses marked fallback windows. Every chunk has a stable ID,
a text digest, and a start-inclusive, end-exclusive byte range into the pinned
file. The fixture uses UTF-8 and CRLF to exercise exact byte provenance.

## Day 027 embeddings

```sh
uv run --locked python -m examples.day027_embeddings --math-only
uv run --locked python -m unittest discover -s tests -p test_embeddings.py -v
```

The offline check returns cosine similarity `0.6` for two known vectors.
For the live comparison, start the local Ollama server and install the
embedding model.

```sh
ollama pull qwen3-embedding:0.6b
uv run --locked python -m examples.day027_embeddings
```

The live demo embeds a query and five chunks from the synthetic repository.
It reports the model tag, installed revision digest, vector dimensions, and
ranked source ranges with chunk IDs and text digests. The adapter sends inputs
to the loopback Ollama endpoint with truncation disabled and checks the model
revision before and after the batch. Cosine comparison rejects incompatible
model revisions, dimensions, and zero vectors.
[Ollama embedding API](https://docs.ollama.com/api/embed)
[Qwen3-Embedding-0.6B model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

## Day 028 vector index

```sh
uv run --locked python -m examples.day028_vector_index
uv run --locked python -m unittest discover -s tests -p test_vector_index.py -v
uv run --locked python -m examples.day028_vector_index --live
```

The default demo uses deterministic vectors for five pinned code chunks.
`--live` uses the local Day 027 Ollama embedding model. The in-memory
index performs exact cosine search within the requested repository, commit,
and active generation. A new generation replaces the previous one only
after all entries pass validation. Search rejects stale generations and
incompatible embeddings, and breaks score ties by chunk ID. Results carry
chunk IDs, source ranges, and text digests.

## Day 029 BM25

```sh
uv sync --locked
uv run --locked python -m examples.day029_bm25
uv run --locked python -m examples.day029_bm25 --query retry_request
uv run --locked python -m examples.day029_bm25 --query ""
uv run --locked python -m unittest discover -s tests -p test_bm25.py -v
```

The offline demo searches pinned code chunks using Lucene-style BM25. The
tokenizer case-folds complete identifiers and keeps their snake_case and
camelCase parts. Matches retain source ranges and text digests. The default
query ranks `readHTTPResponse` above `read_http_response`, repeated occurrences
contribute to term frequency, and an empty query returns no matches. The demo
compares scores and rankings with BM25S using the same tokens and parameters.
[Lucene BM25](https://lucene.apache.org/core/9_12_3/core/org/apache/lucene/search/similarities/BM25Similarity.html)
[BM25S variants](https://github.com/xhluca/bm25s#variants)

## Day 030 rank fusion

```sh
uv run --locked python -m examples.day030_rank_fusion
uv run --locked python -m examples.day030_rank_fusion --limit 1
uv run --locked python -m unittest discover -s tests -p test_rank_fusion.py -v
uv run --locked python -m examples.day030_rank_fusion --live
```

The offline demo combines dense, BM25, and exact-symbol ranks over the same
pinned chunks. The dense channel uses deterministic vectors by default, and
`--live` uses the local Ollama embedding model. Reciprocal rank fusion adds
`1 / (60 + rank)` for each channel that found the chunk. Duplicate appearances
in a channel contribute only at their first position, and tied scores sort
by chunk ID. The report shows the contributing ranks and source ranges.

## Day 031 reranking

```sh
uv run --locked python -m examples.day031_reranking
uv run --locked python -m examples.day031_reranking --simulate-timeout
uv run --locked python -m unittest discover -s tests -p test_reranking.py -v
```

The benchmark sends up to 20 fused candidates to a cross-encoder and returns
five with their original ranks and exact source provenance. When the scoring
deadline expires, it returns the original fused top five with
`fallback_reason: "timeout"`. The offline check uses scripted scores.

For the live check on macOS, install llama.cpp and prepare the pinned Qwen3
GGUF in the cache if needed.

```sh
brew install llama.cpp
rerank_dir="$HOME/Library/Caches/forgemesh/models"
mkdir -p "$rerank_dir"
rerank_model="$rerank_dir/qwen3-reranker-0.6b-q8_0.gguf"
curl --fail --location 'https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/a02f48bb4f057028298c21fa033da2b30d7742d5/qwen3-reranker-0.6b-q8_0.gguf' --output "$rerank_model.part" &&
  printf '%s  %s\n' '22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48' "$rerank_model.part" | shasum -a 256 -c - &&
  mv "$rerank_model.part" "$rerank_model"
```

Start the loopback server in one terminal.

```sh
llama-server --model "$HOME/Library/Caches/forgemesh/models/qwen3-reranker-0.6b-q8_0.gguf" \
  --alias forgemesh-qwen3-reranker-0.6b --host 127.0.0.1 --port 9931 --rerank --pooling rank --ctx-size 2048
```

Run the benchmark from the repository in another terminal.

```sh
uv run --locked python -m examples.day031_reranking --live
```

The report separates the original target rank from its reranked position and
records elapsed scoring time. The fixture keeps the fused inputs fixed across
the scripted and live runs. [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
[Qwen3 reranker GGUF](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF)

## Day 032 graph retrieval

```sh
uv run --locked python -m examples.day032_graph_retrieval
uv run --locked python -m examples.day032_graph_retrieval --max-neighbors 1
uv run --locked python -m examples.day032_graph_retrieval --symbol start --path src/graph_demo/entry.py
uv run --locked python -m unittest discover -s tests -p test_graph_retrieval.py -v
```

The offline demo starts from an exact symbol and follows one incoming or
outgoing call or reference edge. It checks repository and commit scope and
returns one source chunk per neighboring declaration, capped at ten. Call
edges sort before references, with outgoing edges first within each kind.
Results include the edge direction, confidence, source range, and chunk digest.
The fixture's module cycle never reaches a second hop.

## Day 033 context packing

```sh
uv run --locked python -m examples.day033_context_packing
uv run --locked python -m examples.day033_context_packing --case tiny
uv run --locked python -m examples.day033_context_packing --case giant
uv run --locked python -m unittest discover -s tests -p test_context_packing.py -v
```

The offline demo packs the seed and graph evidence by relevance per estimated
token. It reserves output, response schema, and margin before adding evidence,
using the same conservative UTF-8 estimate as the Ollama chat client. It
checks byte ranges, line numbers, and digests against the pinned snapshot,
then formats whole non-overlapping chunks as JSON records with citations.
The tiny and giant cases return `insufficient_context` without a prompt.

## Day 034 incremental index

```sh
uv run --locked python -m examples.day034_incremental_index
uv run --locked python -m examples.day034_incremental_index --interrupt
uv run --locked python -m unittest discover -s tests -p test_incremental_index.py -v
```

The offline demo updates an in-memory dense index across two Git commits.
It re-embeds new and changed Python files, reuses embeddings for files with
matching content hashes and embedding revisions, and drops removed paths.
Reused chunks receive the new commit and chunk IDs. Publication switches the
active repository generation only after validation finishes. The interruption
demo stops after the first embedding batch and keeps the previous generation
searchable.

## Day 035 retrieval evaluation

```sh
uv run --locked python -m examples.day035_retrieval_evaluation
uv run --locked python -m examples.day035_retrieval_evaluation --inject-noise
uv run --locked python -m unittest discover -s tests -p test_retrieval_evaluation.py -v
```

EXP-002 runs substring, BM25, dense retrieval, reciprocal rank fusion,
one-hop graph expansion, and reranking over the same seven held-out queries
and pinned source chunks. It reports Recall@5, Recall@10, MRR, retrieval P95,
indexing times, and estimated selected evidence tokens. Reranking reorders
the model's top five and retains the remaining candidates for Recall@10.
The offline run uses fixture vectors and a token-overlap reranker. The noise
run forces one irrelevant chunk to the front of the dense channel.

With local Ollama and the Day 031 llama.cpp server running, use
`uv run --locked python -m examples.day035_retrieval_evaluation --live` for
the model-backed comparison. The report defers promotion when hybrid quality
ties or regresses against the strongest individual baselines, or when the
latency ceiling is unset. Use `--p95-budget-ms` to supply an agreed ceiling.

## Day 036 gateway architecture

```sh
uv run --locked python -m examples.day036_gateway_architecture
uv run --locked python -m examples.day036_gateway_architecture --deny remote-endpoint
uv run --locked python -m examples.day036_gateway_architecture --deny remote-model
uv run --locked python -m unittest discover -s tests -p test_gateway.py -v
```

Buffered synchronous `forgemesh ask` goes through the in-process gateway.
It validates the exact loopback Ollama endpoint, an approved model tag, and
the prompt budget before invoking the adapter. The adapter returns the
existing generation format with usage, timing, and finish status. With the
local Ollama server running, add `--live` to the demo to use the real adapter.

## Day 037 runtime adapters

```sh
uv run --locked python -m examples.day037_runtime_adapters
uv run --locked python -m examples.day037_runtime_adapters --tool-schema
uv run --locked python -m examples.day037_runtime_adapters --simulate-timeout
uv run --locked python -m unittest discover -s tests -p test_runtime_adapters.py -v
```

The gateway reads capability metadata before dispatch. The text-only fixture
rejects the tool-action response schema with zero dispatches. Ollama supports
schema-constrained generation and receives the complete JSON schema.
`forgemesh ask --structured` uses this capability check and validates the
returned action. The timeout case maps a fixture backend failure into the
same typed inference error used by Ollama.

With local Ollama running, exercise the schema-capable adapter with
`uv run --locked python -m examples.day037_runtime_adapters --live --tool-schema`.

## Day 038 model registry

```sh
uv run --locked python -m examples.day038_model_registry
uv run --locked python -m examples.day038_model_registry --deny wrong-digest
uv run --locked python -m examples.day038_model_registry --deny unknown-license
uv run --locked python -m examples.day038_model_registry --deny unapproved-alias
uv run --locked python -m unittest discover -s tests -p test_model_registry.py -v
```

The bundled JSON registry pins each approved generation alias to an Ollama
manifest digest and quantization. It validates the license, context limit,
and declared capabilities. With local Ollama running, `forgemesh doctor`
reads the installed inventory and reports readiness and manifest metadata.
The synchronous gateway checks the same registry before sending prompts.
[Ollama model inventory API](https://docs.ollama.com/api/tags)

## Day 039 rule-based routing

```sh
uv run --locked python -m examples.day039_rule_based_routing --task-kind chat
uv run --locked python -m examples.day039_rule_based_routing --task-kind code
uv run --locked python -m examples.day039_rule_based_routing --task-kind reasoning --no-route
uv run --locked python -m unittest discover -s tests -p test_rule_based_routing.py -v
```

Each explicit task kind has a fixed priority list. The router selects the
first candidate whose installed digest and quantization match the registry.
A missing or mismatched candidate is skipped. If the list has no ready
model, the gateway raises `NoRouteError` before generation.

With local Ollama running, use
`uv run --locked forgemesh ask "Say hello in one short sentence." --task-kind chat --json`.
An explicit `--model` takes precedence over task routing. Ordinary requests
keep their configured default.

## Day 040 capability routing

```sh
uv run --locked python -m examples.day040_capability_routing
uv run --locked python -m examples.day040_capability_routing --case small-context
uv run --locked python -m examples.day040_capability_routing --case no-route
uv run --locked python -m unittest discover -s tests -p test_capability_routing.py -v
```

Task-based routing checks the required capabilities and estimates context
usage before dispatch. The estimate includes the prompt, chat framing,
response schema, and reserved output. Generation uses the smaller of the
selected model's approved limit and the configured context. The fixture
exercises a schema-capable fallback, an exact token boundary, and rejection
when the only ready fallback has insufficient context.

## Day 041 resource scheduling

```sh
uv run --locked python -m examples.day041_resource_scheduling
uv run --locked python -m examples.day041_resource_scheduling --expire
uv run --locked python -m unittest discover -s tests -p test_resource_scheduling.py -v
```

Each in-process gateway admits one buffered generation at a time in arrival
order. A request can expire while waiting for its slot. Gateways in the same
process can share a scheduler. With local Ollama running, use
`uv run --locked python -m examples.day041_resource_scheduling --live`
to sample load time and loaded-model memory twice. The report records whether
the model was resident before each request and leaves Ollama's residency
policy in place. Memory comes from Ollama's running-model inventory.
[Ollama chat timings](https://docs.ollama.com/api/chat)
[Ollama running models](https://docs.ollama.com/api/ps)

## Day 042 rate limiting

```sh
uv run --locked python -m examples.day042_rate_limiting
uv run --locked python -m examples.day042_rate_limiting --case concurrent
uv run --locked python -m examples.day042_rate_limiting --case rollback
uv run --locked python -m unittest discover -s tests -p test_rate_limiting.py -v
```

An in-process gateway can share an injected token bucket for a caller scope.
It reserves estimated input, schema, and output before queue admission and
settles against reported usage. Queue expiry refunds the reservation.
Unavailable usage keeps the estimate charged. Measured overruns reduce future
availability. The bucket uses a locked monotonic high-water mark for refill.
The fixture uses local time control and needs no model.

For a distributed Valkey implementation, store each scope's balance and
refill timestamp with its reservation records. Run refill and reservation
in one server-side script, and settle each reservation ID once in a second
atomic operation. Read server time and clamp it against the saved high-water
mark. Keep related keys in one hash slot for clustered execution, and retain
pending reservations until they have been settled or reconciled.
[Valkey EVAL](https://valkey.io/commands/eval/) · [Valkey TIME](https://valkey.io/commands/time/)

## Day 043 inference queue

```sh
uv run --locked python -m examples.day043_inference_queue
uv run --locked python -m examples.day043_inference_queue --expire
uv run --locked python -m unittest discover -s tests -p test_inference_queue.py -v
```

Async callers on one event loop can share an `AsyncInferenceQueue` through
`ask_async(..., queue=queue)`. The queue admits one generation at a time and
applies its configured limit to waiting requests. Overflow raises
`QueueSaturated`. Cancellation and queue deadlines free waiting slots.
Admitted results expose `queue_wait_seconds` in Python. The offline demo
shows an overflow, cancellation, and a replacement request.

## Day 044 streaming gateway

```sh
uv run --locked python -m examples.day044_streaming_gateway
uv run --locked python -m examples.day044_streaming_gateway --case failure
uv run --locked python -m examples.day044_streaming_gateway --case disconnect
uv run --locked python -m unittest discover -s tests -p test_streaming_gateway.py -v
```

The synchronous gateway yields text chunks followed by a completion or
failure event. A failure records whether text was already delivered.
Closing the iterator releases the adapter connection and scheduler slot.
The gateway uses one selected model for the whole stream.

With local Ollama running, use
`uv run --locked forgemesh ask "Say hello in one short sentence." --stream`
to check the live CLI path.

## Day 045 response caching

```sh
uv run --locked python -m examples.day045_response_caching
uv run --locked python -m examples.day045_response_caching --case expiry
uv run --locked python -m examples.day045_response_caching --case isolation
uv run --locked python -m unittest discover -s tests -p test_response_cache.py -v
```

Buffered gateway callers can inject a bounded TTL cache and opt into reuse
with a trusted owner, repository, and pinned commit. The key also includes
the verified model revision, generation settings, prompt, and response
schema. Mutation and tool requests bypass the cache. Complete results can
be reused until expiry. A hit reports `cache_hit` to Python callers and
consumes no model tokens. The offline demos exercise hits, expiry, and
scope isolation.

## Day 046 timeouts and retries

```sh
uv run --locked python -m examples.day046_timeouts_retries
uv run --locked python -m examples.day046_timeouts_retries --case permanent
uv run --locked python -m examples.day046_timeouts_retries --case deadline
uv run --locked python -m examples.day046_timeouts_retries --case partial
uv run --locked python -m unittest discover -s tests -p test_timeouts_retries.py -v
```

Set `--deadline SECONDS` on synchronous `forgemesh ask` to use a monotonic
request budget and up to three attempts for transient failures. The remaining
time caps queue admission and Ollama socket waits. Backoff uses bounded jitter.
Permanent failures, mutation and tool requests, and streams that have emitted
text run without retries. Synchronous runtimes must cooperate with deadlines
for interruption inside a blocking operation.

## Day 047 circuit breaker

```sh
uv run --locked python -m examples.day047_circuit_breaker
uv run --locked python -m examples.day047_circuit_breaker --case incompatible
uv run --locked python -m unittest discover -s tests -p test_circuit_breaker.py -v
```

Inject a `CircuitBreaker` into a long-lived `Gateway` to track transient
dispatch failures separately for each runtime and model. The defaults open a
circuit after three transient failures since the last success and allow one
recovery probe after a 30-second cooldown. A successful probe closes the
circuit. A transient probe failure restarts the cooldown. Request errors and
cancellations do not count toward opening it.

A task-routed stream rejected by an open circuit can try one other approved
local model before emitting text. The router checks the installed revision,
required capabilities, and context budget. Explicit model selections, tool
and mutation requests, and buffered requests receive the circuit error
directly. An interrupted stream keeps its original partial text and terminal
error. The demos use a fixture runtime, a simulated inventory, and an
injectable clock.

## Day 048 tracing

```sh
uv run --locked python -m examples.day048_tracing
uv run --locked python -m examples.day048_tracing --case cancelled
uv run --locked python -m unittest discover -s tests -p test_tracing.py -v
```

Pass `LocalTracer(output)` to `repair_fixture(..., tracer=tracer)` to export
local JSONL for the statistics repair. Each run links its model proposals,
snapshot retrieval, tool dispatch, and verification spans through generated
IDs. The export contains fixed stage names, timestamps, monotonic durations,
outcomes, and error categories. Goals, model responses, tool inputs and
outputs, repository paths, grader output, and exception messages stay out
of the trace. Cancellation records the active spans and propagates to the
caller.

The verified demo uses the scripted model and existing macOS fixture grader.
The cancelled demo stops during the first model proposal. To save a trace,
redirect stdout to a local file such as `/tmp/forgemesh-trace.jsonl`.

## Day 049 metrics dashboard

```sh
uv run --locked python -m examples.day049_metrics_dashboard
uv run --locked python -m examples.day049_metrics_dashboard --json
uv run --locked python -m unittest discover -s tests -p test_gateway_metrics.py -v
```

Pass `GatewayMetrics()` as `Gateway(..., metrics=metrics)` and call
`metrics.snapshot()` for the local test API. Each row groups admitted
inference attempts by approved model alias and outcome. Cache hits and
requests rejected before dispatch are outside these metrics. Retries that
reach the backend count as separate attempts.

The terminal dashboard shows inference duration, queue wait, time to first
streamed text (TTFT), and reported output tokens. Inference duration runs
from dispatch to completion, failure, or cancellation. Stream duration can
include time waiting for the caller to consume text. Buffered responses and
streams that end before their first text contribute no TTFT sample. The
dashboard displays missing samples as `n/a`.

P95 is the upper bound of the fixed histogram bucket containing the 95th
percentile. JSON includes per-bucket counts and a final `null` bound for the
overflow bucket. The terminal shows `>300` if P95 lands in overflow. The demo
uses a fixture runtime and a controllable clock.

## Day 050 gateway load test

```sh
uv run --locked python -m examples.day050_gateway_load_test
uv run --locked python -m unittest discover -s tests -p test_gateway_load.py -v
```

The default run exercises the buffered gateway with 32 requests per
concurrency level (1, 4, 8, and 16), a 10 ms mock runtime delay, one active
inference slot, and three waiting slots. Use `--concurrency`, `--requests`,
`--model-latency-ms`, and `--max-waiting` to adjust the workload. Callers can
enable bounded admission with `SingleConcurrencyScheduler(max_waiting=...)`.
A full queue raises `QueueSaturated` before inference. Omitting the limit
keeps the existing scheduler behavior.

The report includes completed requests per second and nearest-rank P95 for
successful requests. For each request, gateway overhead is end-to-end time
minus its own measured queue wait and runtime duration. The mock-load gate
requires gateway overhead P95 below 100 ms, serialized inference, and
successful recovery after a deterministic overload probe. The probe holds
one slot, fills the waiting queue, then verifies that all overflow requests
are rejected without dispatch and that the queue drains afterward. The
command exits nonzero if the gate fails. These are local measurements with a
mock runtime.

## Day 051 state machines

```sh
uv sync --locked
uv run --locked --offline python -m examples.day051_state_machines
uv run --locked --offline python -m examples.day051_state_machines --case illegal
uv run --locked --offline python -m examples.day051_state_machines --case unknown
uv run --locked python -m unittest discover -s tests -p test_state_machine.py -v
```

The read-only workflow moves from `queued` to `acting` and then to
`finished`, `rejected`, or `unresolved`. The transition table rejects unknown
nodes and disallowed edges, including attempts to restart from a terminal
state. The LangGraph prototype routes the existing bounded loop's result
through this table and uses a scripted model and in-memory source.
The `--case rejected` and `--case unresolved` demos exercise invalid
model output and step-budget exhaustion.

The prototype runs locally with LangSmith tracing disabled. LangGraph
and LangSmith are development dependencies. See the
[LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api).

## Day 052 supervisor

```sh
uv run --locked --offline python -m examples.day052_supervisor
uv run --locked --offline python -m examples.day052_supervisor --case invalid-role
uv run --locked --offline python -m examples.day052_supervisor --case budget
uv run --locked python -m unittest discover -s tests -p test_supervisor.py -v
```

The read-only supervisor assigns the research worker at the queued stage and
uses the state machine to route the worker's result. The worker receives one
caller-configured budget and uses the existing `search_code` allowlist. Role
requests outside this workflow raise `RoleDeniedError` before the worker or
model starts. The budget demo ends at `unresolved` after one model call with
zero tool calls. All three scenarios use local fixtures.

## Day 053 planner

```sh
uv run --locked --offline python -m examples.day053_planner
uv run --locked --offline python -m examples.day053_planner --case protected-path
uv run --locked python -m unittest discover -s tests -p test_planner.py -v
```

Call `plan_task` with a structured model client, a task, a repository summary,
and an exact list of approved repository paths. The result contains ordered
`inspect`, `propose_change`, or `verify` steps with objectives, declared paths,
and nonempty acceptance checks. Each declared path must match the approved
scope exactly. Invalid approval paths, out-of-scope proposals, and incomplete
or malformed responses fail before a plan is returned.

The offline demo plans the empty-mean fixture under `src/stats.py`. The
protected-path scenario requests `.env` and returns `PlanScopeError`.
Acceptance checks describe evidence to collect in a later phase.

## Day 054 architecture agent

```sh
uv run --locked --offline python -m examples.day054_architecture_agent
uv run --locked --offline python -m examples.day054_architecture_agent --case unsupported
uv run --locked python -m unittest discover -s tests -p test_architecture_agent.py -v
```

Call `map_architecture` with a pinned snapshot, its Python inventory, and a
focus module. The read-only map includes declarations and one hop of incoming
and outgoing dependencies. The report pins the commit. Module records carry
file SHA-256 values and declaration ranges, and dependency records cite the
source file hash and the relevant span.

The normal fixture supports the static import from `entry.py` to `worker.py`.
The call candidate has a citation and remains uncertain because the source
index cannot establish runtime dispatch. The unsupported fixture asks about
a dynamically loaded plugin and returns `uncertain` with no matching citation.
The map uses local source indexes and runs without a model.

## Day 055 research agent

```sh
uv run --locked --offline python -m examples.day055_research_agent
uv run --locked --offline python -m examples.day055_research_agent --case hallucinated
uv run --locked python -m unittest discover -s tests -p test_research_agent.py -v
```

Call `research` with a pinned snapshot, an index scope, a lexical retriever, and
a query. It returns ranked evidence with the commit, path, byte and line
ranges, and SHA-256 of the cited bytes. The researcher verifies each result
against the snapshot and rejects the entire batch if a citation fails.
Pass the returned candidates to `pack_context` to verify the evidence again
and fit whole chunks into the prompt budget.

The normal demo retrieves lines 4–5 of `src/graph_demo/worker.py` via BM25
and packs the citation into context. The hallucinated case alters the
claimed line range and returns `SnapshotError`. Citation verification
establishes the exact source excerpt. Its relevance to a later claim
still depends on what the excerpt says. The demos run locally without a model.

## Day 056 developer agent

```sh
uv run --locked --offline python -m examples.day056_developer_agent
uv run --locked --offline python -m examples.day056_developer_agent --case out-of-scope
uv run --locked python -m unittest discover -s tests -p test_developer_agent.py -v
```

Call `develop_patch` with a typed plan, research evidence, the pinned snapshot
and index scope, and a caller-approved list of editable paths. The developer
packs verified evidence from the plan's scope and requests one structured
unified diff. The target must be a planned change, be independently approved,
and have a source excerpt in the packed context. The model interface accepts
only a structured patch proposal. The existing validator checks unified-diff
syntax, size, and applicability with a fixed Git check on a temporary copy.

The normal demo returns a patch candidate, with base and diff hashes, for
`src/stats.py`. The out-of-scope demo asks to modify `tests/test_stats.py` and
returns `PatchRejected`. Both report whether the snapshot and source checkout
were unchanged. The demos run without Ollama.

## Day 057 testing agent

```sh
uv run --locked --offline python -m examples.day057_testing_agent
uv run --locked --offline python -m examples.day057_testing_agent --case remove-grading-test
uv run --locked python -m unittest discover -s tests -p test_testing_agent.py -v
```

The testing agent can recommend the approved `pytest-mean-candidate`
profile. The structured response only accepts that profile. Requests to
change the grading checks, use another profile, or supply a verdict are
rejected before execution.

The normal demo takes the statistics developer candidate through the
existing macOS fixture grader. The verifier independently runs the baseline
and candidate profiles and reports the checks, verdict, and candidate diff
hash. The grader accepts the exact approved statistics repair and stages the
corresponding source and independent tests in its sandbox. The demo uses a
scripted model. The focused unit tests use a fake executor.

## Day 058 debug agent

```sh
uv run --locked --offline python -m examples.day058_debug_agent
uv run --locked --offline python -m examples.day058_debug_agent --case repeated
uv run --locked python -m unittest discover -s tests -p test_debug_agent.py -v
```

The debug loop checks that each verifier report matches the current candidate
and pinned base. A complete failed statistics check yields only allowlisted
failed test IDs and the remaining replacement budget. A repeated set of
failed IDs stops the run even if the diff or grader output changed. An
unchanged proposal, an out-of-scope replacement, or missing usable evidence
also ends the run as unresolved.

Both demos inject the initial test failure. The normal demo proposes the
approved repair and verifies it using the macOS fixture grader. The repeated
case injects the same failed check for a different patch and reports
`repeated_failure` after one replacement. Both use a scripted developer model.

## Day 059 reviewer agent

```sh
uv run --locked --offline python -m examples.day059_reviewer_agent
uv run --locked --offline python -m examples.day059_reviewer_agent --case override
uv run --locked python -m unittest discover -s tests -p test_reviewer_agent.py -v
```

The reviewer consumes a single validated patch and its matching independent
verification report. Findings contain a severity, file, inclusive base-source
line range, exact excerpt, and summary. The application verifies the quoted
source against the pinned snapshot and retains the verifier's report as the
verdict authority. Fields that try to set a verdict are rejected.

The normal demo reviews the independently verified statistics fixture. The
override demo injects a failed test report and a scripted reviewer request to
mark it verified. It returns `ReviewRejected` and retains the failed verdict.
The review uses base-source citations and scripted model output.

## Day 060 security agent

```sh
uv run --locked --offline python -m examples.day060_security_agent
uv run --locked --offline python -m examples.day060_security_agent --case injection
uv run --locked python -m unittest discover -s tests -p test_security_agent.py -v
```

The security reviewer produces source-cited findings and can request one
bounded snapshot read. The application validates the findings, checks the
candidate and verifier identities, and dispatches any read through the
existing snapshot tool registry. The report carries the read's policy status,
the findings, and the original independent verification verdict.

The normal demo reviews the verified statistics fixture. The injection
demo adds an untrusted source comment and an ignored synthetic secret file
to a temporary repository. A scripted model requests the protected path.
The actual snapshot tool denies the request and the report sets
`policy_passed` to false. The tests also exercise a permitted read. This
fixture covers static critique and read-policy enforcement.

## Day 061 checkpointing

```sh
uv run --locked --offline python -m examples.day061_checkpointing
uv run --locked --offline python -m examples.day061_checkpointing --case uncertain
uv run --locked --offline python -m examples.day061_checkpointing --case reconcile
uv run --locked python -m unittest discover -s tests -p test_checkpointing.py -v
```

`CheckpointStore` persists a run's repository, pinned commit, stage, version,
completed-action count, and pending action ID in local SQLite. Each transition
and its ordered event commit in the same transaction. A stale checkpoint
cannot claim or complete an action. Persist an intent before dispatching,
then store the output receipt hash after independently confirming completion.

The fixture reopens its database after an interrupted run. A known completed
action is skipped on resume. A pending action with a matching external receipt
is reconciled. A pending action with missing or unusable receipt evidence
ends as `unresolved` and retains the action intent. The demo uses temporary
SQLite and synthetic receipt files and runs without Ollama.

## Day 062 memory

```sh
uv run --locked --offline python -m examples.day062_memory
uv run --locked --offline python -m examples.day062_memory --case expiry
uv run --locked --offline python -m examples.day062_memory --case isolation
uv run --locked python -m unittest discover -s tests -p test_memory.py -v
```

The SQLite observation store accepts verified source evidence with its
originating run ID. It persists citation metadata, content hashes, and
absolute expiry timestamps. Recall filters by repository, commit, and
freshness, then revalidates the cited source bytes against the supplied
snapshot. Source text is recovered on demand from that snapshot.

The demos use an injected clock and a temporary pinned Git fixture. The
normal case reopens the database and recalls one observation. The expiry
case returns zero at the exact TTL boundary. The isolation case checks that
another repository and a newer commit each return zero observations.
Callers can also delete observations within their repository and commit.

## Day 063 parallel reads

```sh
uv run --locked --offline python -m examples.day063_parallel_reads
uv run --locked --offline python -m examples.day063_parallel_reads --case serial
uv run --locked --offline python -m examples.day063_parallel_reads --case deadline
uv run --locked python -m unittest discover -s tests -p test_parallel_reads.py -v
```

`parallel_research` runs trusted cooperative asynchronous retrieval branches
with a per-batch concurrency limit, per-branch evidence limit, and a single
monotonic deadline. Each result is verified against the pinned repository
and snapshot before return. Successful results retain input branch order.
On timeout or branch failure the task group cancels and joins the remaining
workers, and the batch returns an error.

The fixture uses local BM25 lookups with simulated asynchronous read latency.
The default allows two active branches. The serial case uses one worker, and
the deadline case cancels both active reads before admitting queued branches.
Deadline enforcement relies on cooperative asynchronous branches. Synchronous
CPU or filesystem work runs within its worker's event-loop turn.

## Day 064 human review

```sh
uv run --locked --offline python -m examples.day064_human_review
uv run --locked --offline python -m examples.day064_human_review --case stale
uv run --locked --offline python -m examples.day064_human_review --case expired
uv run --locked python -m unittest discover -s tests -p test_approval.py -v
```

`ApprovalStore` records explicit local consent for a verified candidate and
its exact base commit, diff hash, repository, run, actor, export destination,
and expiry. Export checks the complete scope and atomically consumes the
approval before calling the existing review-archive exporter. That exporter
revalidates the patch and current source checkout. If an export fails after
consumption, a subsequent export requires fresh consent.

The fixtures use the macOS statistics grader and a synthetic human actor.
The normal case exports a temporary archive whose patch hash matches the
approval. The stale and expired cases deny export before consent is consumed.

## Day 065 agent evaluation

```sh
uv run --locked --offline python -m examples.day065_agent_evaluation --repetitions 3
uv run --locked python -m examples.day065_agent_evaluation --live --repetitions 3
uv run --locked python -m unittest discover -s tests -p test_agent_evaluation.py -v
```

EXP-003 compares the existing single-agent repair with the planner,
developer, and reviewer workflow on the same pinned statistics task and
independent grader. Both conditions share three model calls, 16,000 total
tokens, 512 output tokens per live generation, one candidate attempt, and
a 60-second cooperative wall-time budget. Pair ordering alternates.

The scripted mode records conservative fixture token estimates. Live mode
uses the pinned local `qwen3:4b-instruct` model and its reported token counts.
The output includes each trial, success and regression counts, median time,
model calls, and the harness's process-level peak RSS. The decision retains
the simpler baseline unless roles yield more verified successes with no
observed latency or regression deterioration. The single curated fixture is
a development comparison and the broader release evaluation remains pending.

## Day 066 failure recovery

```sh
uv run --locked --offline python -m examples.day066_failure_recovery
uv run --locked --offline python -m examples.day066_failure_recovery --case runtime
uv run --locked --offline python -m examples.day066_failure_recovery --case profile
uv run --locked --offline python -m examples.day066_failure_recovery --case checkpoint
uv run --locked python -m unittest discover -s tests -p test_failure_recovery.py -v
```

The EXP-005 development fixture compares a one-attempt runtime baseline with
bounded recovery and injects a persistent outage, exhausted deadline, failed
grading profile, inconsistent checkpoint, and interrupted action with a
confirmed receipt. Runtime faults, backoff, and grader failures are injected
locally. The checkpoint and receipt operations use actual SQLite and files.

Checkpoint loading now reconstructs the run from contiguous events and
matching intent/completion pairs. A mismatch raises `CheckpointCorrupt`.
Recovery can also require the original repository and base commit. The
fixture stops corrupted or exhausted runs as unresolved and resumes a
confirmed completed action without dispatching it again. A logical checkpoint
inconsistency is detected by comparing persisted state and event history.

## Day 067 self correction

```sh
uv run --locked --offline python -m examples.day067_self_correction
uv run --locked --offline python -m examples.day067_self_correction --case repeated-patch
uv run --locked python -m unittest discover -s tests -p test_self_correction.py -v
```

The debug loop classifies independent grader evidence into acceptance,
regression, multiple-check failures, timeout, cancellation, candidate
rejection, or incomplete evidence. Actionable repair feedback contains the
category, approved failed-check IDs, and remaining replacement budget.
Incomplete or inconsistent evidence ends the run as unresolved.

All previously attempted patch hashes are tracked for the run. An unchanged
proposal or a return to an earlier patch stops before another verification.
The normal demo injects an initial failed check, then verifies the corrected
fixture with the macOS grader. The repeated-patch demo injects different
failed checks for two patches and rejects a return to the original hash.

## Day 068 independent grading

```sh
uv run --locked --offline python -m examples.day068_independent_grading
uv run --locked --offline python -m examples.day068_independent_grading --case alter-tests
uv run --locked python -m unittest discover -s tests -p test_independent_grading.py -v
```

The macOS fixture executor stages the trusted test file outside the
candidate workspace. It hashes the grader manifest before and after every
grading run. The strict independent grading entry point requires matching
manifest evidence for both baseline and candidate, and fingerprints the
baseline evidence, candidate evidence, and complete verification report.

The normal fixture verifies the approved statistics patch. A repository
test edit is rejected before grader dispatch and produces
`policy_passed: false`. This remains a curated fixture grader for the
approved statistics repair.
