# Module Reference: `llm` (Dual-Tier Model Separation)

The `llm` package implements the dual-tier cognitive architecture of the orchestrator. It establishes a unified interface for model interactions, an HTTP client with transient retry handling, the multi-hat persona engine, and an offline deterministic simulator.

## Package Architecture

```mermaid
classDiagram
    class LLMClient {
        <<interface>>
        +Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error)
    }

    class httpClient {
        -endpoint string
        -model string
        -apiKey string
        -maxRetries int
        -hc *http.Client
        +Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error)
    }

    class MockClient {
        -model string
        -latency time.Duration
        +Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error)
    }

    class LRMPersonaEngine {
        -client LLMClient
        -personas map[Hat]Persona
        -repairAttempts int
        +Converse(ctx context.Context, in ConversationInput) (ConversationReply, error)
        +DraftPlan(ctx context.Context, in PlanningInput) (PlanSpec, error)
        +ReconcileEpic(ctx context.Context, in EpicReconcileInput) (PlanSpec, error)
        +Triage(ctx context.Context, in TriageInput) (Remediation, error)
        +Review(ctx context.Context, in ReviewInput) (ReviewVerdict, error)
        +InterpretClarification(ctx context.Context, in ClarificationInput) (ClarificationInterpretation, error)
    }

    LLMClient <|.. httpClient
    LLMClient <|.. MockClient
    LRMPersonaEngine --> LLMClient
```

---

## 1. Unified Interface: `LLMClient`

All model invocations flow through a single, concurrent-safe interface defined in [`llm/client.go`](../llm/client.go):

```go
type LLMClient interface {
    Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error)
}
```

### Request and Response Structure
- [`CompletionRequest`](../llm/client.go):
  - `Model`: Optional model identifier override.
  - `Messages`: Chronological message transcript (`system`, `user`, `assistant`).
  - `Temperature` & `MaxTokens`: Sampling controls.
  - `JSONMode`: Requests JSON-constrained completion.
  - `Tag`: Non-wire caller identification tag (e.g. `lrm:reviewer`, `lrm:tech_lead`, `worker:code_gen`). Used for logging and deterministic mock dispatch.
  - `Metadata`: Structured, non-wire context hints (e.g. task IDs, fields, attempt counts) consumed by mocks and observability layers.
- [`CompletionResponse`](../llm/client.go):
  - `Content`: Primary completion text or JSON payload.
  - `Usage`: Token accounting (`PromptTokens`, `CompletionTokens`, `TotalTokens`).
  - `Latency`: Duration of the call.

---

## 2. Multi-Hat Persona Engine: `LRMPersonaEngine`

The [`LRMPersonaEngine`](../llm/lrm.go) wraps a single underlying `lrmClient`. By dynamically swapping cognitive hats (system prompts, sampling parameters, and output contracts), it allows one model to fulfill diverse reasoning responsibilities:

### Cognitive Hats & Contracts

| Hat | Persona Purpose | Primary Method | Output Type |
| :--- | :--- | :--- | :--- |
| **Conversational** | Live status answers, blocker explanation, directive detection | `Converse()` | [`ConversationReply`](../llm/schema.go) |
| **Planner** | Decomposes directives into DAG-based Epics, Stories, Tasks & `ProjectContract` | `DraftPlan()` | [`PlanSpec`](../llm/schema.go) |
| **Tech Lead** | Pre-decomposes deferred Epics and reconciles delta drift during 1-Epic Lookahead | `ReconcileEpic()` | [`PlanSpec`](../llm/schema.go) |
| **Reviewer** | Validates worker outputs against task acceptance criteria & `UpstreamExports` | `Review()` | [`ReviewVerdict`](../llm/schema.go) |
| **Project Manager** | Triages repeatedly failing or ambiguous tasks | `Triage()` | [`Remediation`](../llm/schema.go) |
| **Conversational** (Op: Clarification) | Folds user answers into amended, self-contained task specs | `InterpretClarification()` | [`ClarificationInterpretation`](../llm/schema.go) |

### Self-Repair & Schema Hardening
Models can occasionally emit malformed JSON or violate required schema fields. The `wear[T]()` function incorporates an automated self-repair loop:
1. Strips markdown fences and isolates top-level JSON objects using [`ExtractJSON`](../llm/jsonutil.go).
2. In `ParsePlanSpec`, inspects trailing non-whitespace remainder after `ExtractJSON` and rejects truncated/malformed plans instead of silently dropping later Epics, hoists accidentally nested epics (`hoistNestedEpics`), and normalizes `task_type` (`NormalizeTaskType`).
3. Unmarshals into the strongly-typed target struct and executes semantic validation (`ValidatePlanSpec`).
4. If validation fails, feeds the model's output and the exact validation error back to the assistant in a correction turn (`WithRepairAttempts`, default: 2).

---

## 3. HTTP Transport Client

The [`httpClient`](../llm/http.go) speaks the standard OpenAI-compatible `/v1/chat/completions` API protocol (compatible with vLLM, Ollama, llama.cpp, LocalAI, TGI, and cloud providers).

Features:
- Configurable timeouts and connection pooling via `*http.Client`.
- Bounded exponential-backoff retries on transient errors (network drops, HTTP 429 Too Many Requests, and HTTP 5xx server errors).
- Safety bounds on response body reading (`maxResponseBytes = 8MB`).

---

## 4. Deterministic Mock Engine: `MockClient`

The [`MockClient`](file:///home/jfisher/projects/GoOrchestrator/llm/mock.go) allows running the engine and all test suites completely offline.

It switches behavior based on `CompletionRequest.Tag` and inspects task description keywords to trigger realistic orchestration edge cases:

| Keyword in Task Description | Triggered Scenario | Engine Response |
| :--- | :--- | :--- |
| `flaky` | First worker attempt emits placeholder defect; reviewer rejects with feedback. | Second worker attempt receives feedback and produces valid code (exercises tactical retry). |
| `monolithic` | Repeated worker attempts fail review; attempts exceed `MaxRetries`. | Escalates to Project Manager; PM issues `ActionSplit`, splicing sub-tasks into DAG. |
| `ambiguous` | Reviewer issues `NeedsClarification: true`. | Escalates to PM; PM issues `ActionClarify`, pausing task in `AwaitingClarification`. |

