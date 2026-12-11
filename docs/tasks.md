# Module Reference: `tasks` (Domain-Agnostic Execution Pipeline)

The `tasks` package implements the extensible task execution pipeline. It provides a thread-safe registry for task handlers, defines the standardized input/output contract for leaf tasks, and supplies concrete handlers for source code generation and chunked text extraction.

---

## 1. Task Execution Interface

Task execution is isolated from the orchestration state machine via the [`TaskHandler`](../tasks/registry.go) interface:

```go
type TaskHandler interface {
    Execute(ctx context.Context, input TaskInput) (TaskOutput, error)
    Description() string
}
```

### Context Passing via `TaskInput`
Workers receive strictly scoped, targeted context ([`TaskInput`](../tasks/registry.go)):
- `TaskID`, `Title`, `Description`: The task specification.
- `TaskType`: The registered handler identifier (`"code_gen"`, `"text_extract"`, `"rag_ingest"`, `"rag_search"`).
- `Params`: Type-specific raw JSON parameters (e.g. filename, target language, fields).
- `ProjectContract`: Global module path, language version, and architectural invariants shared across the plan.
- `UpstreamOutputs`: A map of `taskID -> output` containing the primary outputs of **direct upstream dependencies only**.
- `UpstreamExports`: Same-package Go exported symbol signatures extracted in 0ms via `go/ast` (`ExtractGoExports`) to prevent redeclaration and interface drift.
- `Feedback`: The chronological history of reviewer feedback and deterministic gate errors from previous rejected attempts.
- `Clarifications`: User-submitted clarification statements.
- `Attempt`: The current execution attempt number.

### Standardized `TaskOutput`
Handlers return structured artifacts ([`TaskOutput`](../tasks/registry.go)):
- `Content`: The primary output string or JSON payload presented to downstream tasks and reviewers.
- `Artifacts`: Key-value map of file paths to generated source code or file contents (`map[string]string`).
- `Metadata`: Handler-specific execution diagnostics.

---

## 2. Thread-Safe Registry: `Registry`

The [`Registry`](../tasks/registry.go) manages the mapping of task type strings (e.g. `"code_gen"`, `"text_extract"`, `"rag_ingest"`, `"rag_search"`) to handler implementations using an internal `sync.RWMutex`.

Key operations:
- `Register(taskType string, handler TaskHandler)`: Registers a handler.
- `Get(taskType string) (TaskHandler, bool)`: Retrieves a handler for execution.
- `Capabilities() map[string]string`: Returns a map of all registered task types and their descriptions, passed directly to the Planner Hat during plan drafting.

---

## 3. Concrete Handlers

### `CodeGenHandler` ([`tasks/codegen.go`](../tasks/codegen.go))
The `CodeGenHandler` synthesizes source code, unit tests, and interface implementations using the Small Task Model (`workerClient`).

#### Input Parameters (`CodeGenParams`)
- `language`: Target programming language (e.g. `"go"`, `"python"`). Defaults to `"go"`.
- `filename`: Target file path or artifact name (e.g. `"limiter.go"`, `"limiter_test.go"`).
- `package`: Package name for modular languages (e.g. `"limiter"`).

#### Execution Behavior
1. Formats `ProjectContract`, upstream interface contracts, and same-package `UpstreamExports` ("No Redeclaration" rule) into prompt context.
2. Incorporates prior reviewer feedback and deterministic Go gate errors (flagging them as mandatory fixes).
3. Requests raw fenced file blocks (`=== FILE: path/to/file.go ===` with `JSONMode: false`, `MaxTokens: 8192`) to avoid JSON-escaping corruption, while retaining JSON payload parsing as a fallback.
4. Supports Emit-or-Reject (`BLOCKED: <reason>`) when an upstream dependency or requirement makes a file impossible to synthesize safely.
5. Populates `TaskOutput.Artifacts` with the synthesized files.

---

### Deterministic Go Quality Gates ([`tasks/go_syntax_gate.go`](../tasks/go_syntax_gate.go))
Before the LRM Reviewer Hat evaluates Go artifacts, the engine runs deterministic 0ms/offline checks:
1. **`RepairGoArtifacts`**: Auto-repairs common LLM formatting quirks (such as `)\n{` -> `) {`), cleans imports (`repairGoImports`), and runs `go/format.Source`.
2. **`CheckGoArtifacts`**: Validates single-file Go syntax via `go/parser.ParseFile`, checks forbidden import substrings, and includes offending source-line snippets on failure.
3. **`CheckGoPackageVet`**: Materializes cumulative completed artifacts + the current task's artifacts (auto-seeding `go.mod` from `ProjectContract.ModulePath` if absent) and runs duplicate-declaration detection, offline `go vet ./...`, and `go test -timeout 15s ./...`.
4. **`ExtractGoExports` & `HasContractDrift`**: 0ms `go/ast` symbol extraction used both for same-package `UpstreamExports` injection and to skip unnecessary LLM delta reconciliation during 1-Epic Lookahead.

---

### `TextExtractHandler` ([`tasks/extract.go`](../tasks/extract.go))
The `TextExtractHandler` processes unstructured documents and large text bodies, extracting structured data points and insights via chunked analysis.

#### Input Parameters (`TextExtractParams`)
- `document`: Explicit text content to analyze. If omitted, aggregates upstream dependency outputs.
- `fields`: Array of target attributes to extract (e.g. `["goals", "constraints", "deliverables", "risks"]`).
- `chunk_size`: Character threshold for text splitting (defaults to 3,500 characters).

#### Execution Behavior
1. Splits large documents across line boundaries into sequential chunks.
2. Dispatches extraction passes to the worker model for each chunk, querying for facts, entities, keywords, and chunk summaries.
3. Aggregates insights across all chunks, deduplicating entities and keywords into a structured JSON output.

