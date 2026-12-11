# Go Orchestrator (ADK v2 & Strix Halo Heterogeneous Stack)

An event-driven, heterogeneous AI agent orchestration engine written in Go. Built with **Google ADK Go (`google.golang.org/adk/v2`)**, it coordinates multi-tier reasoning models, hierarchical DAG workflow scheduling, and intelligent hardware dispatching across **AMD Strix Halo APUs (Ryzen AI NPU + Zen 5 CPU cluster + RDNA 3.5 GPU)** and remote GPU fleets.

---

## Architecture at a Glance

```mermaid
flowchart TD
    subgraph Intake ["Intake & Streaming (ADK REST / SSE)"]
        CLIENT["Web UI / IDE / Continue / API"]
        ADK_REST["ADK REST & SSE Server (/api/*)"]
        HEALTH["Healthz (/healthz)"]
        WORKER_API["Worker Fleet API (/api/v1/workers)"]
    end

    subgraph AgentLayer ["ADK Agent & Liaison Layer"]
        LIAISON["Root Conversational Liaison (llmagent.New)"]
        TOOLS["ADK Function Tools (functiontool.New)"]
        TOOLS --> T_DRAFT["draft_plan"]
        TOOLS --> T_APPROVE["approve_plan"]
        TOOLS --> T_STATUS["get_plan_status"]
        TOOLS --> T_WORKERS["list_workers"]
        TOOLS --> T_RAG["rag_search"]
    end

    subgraph CoreEngine ["Core Engine Actor & DAG Scheduler"]
        BUS["Concurrent Event Bus (chan any)"]
        ACTOR["Single-Writer Actor Event Loop"]
        DAG["Kahn's Topological DAG Scheduler"]
        SPLICER["ActionSplit Graph Splicer"]
    end

    subgraph Floater ["The Floater (Supervisor Roles)"]
        REVIEWER["Reviewer Hat (Deterministic Quality Gate)"]
        PM["Project Manager Hat (ActionSplit / Triage)"]
    end

    subgraph RoutingLayer ["Context-Aware Worker Router"]
        ROUTER["WorkerRouter (Context-Aware Dispatch)"]
    end

    subgraph HardwareExecution ["Heterogeneous Hardware Fleet"]
        GPU_LOCAL["Local GPU (gpu-local / Strix Halo iGPU)<br/>131k Context | Weight 1.0 | Reviewer + Lookahead + Escalation"]
        GPU_SURGE["Remote Surge GPU Fleet (e.g. Desktop Radeon 9070XT)<br/>Weight 2.0 | Attempts 1–2 Surge + Failover"]
        ZEN5["Zen 5 CPU Cluster<br/>nomic-embed + bge-reranker + Qdrant"]
    end

    CLIENT <--> ADK_REST
    ADK_REST <--> LIAISON
    LIAISON <--> TOOLS
    TOOLS -->|Commands & Queries| BUS
    BUS --> ACTOR

    ACTOR <--> DAG
    ACTOR <--> SPLICER
    ACTOR -->|Validate Output| REVIEWER
    ACTOR -->|Escalate on 413/Failures| PM
    PM -->|Remediation: ActionSplit| SPLICER

    ACTOR -->|Dispatch Leaf Tasks| ROUTER
    ROUTER -- "<= 8192 tokens" --> NPU
    ROUTER -- "> 8192 tokens / Overflow" --> GPU
    T_RAG <--> ZEN5
```

---

## Key Pillars

### 1. Powered by Google ADK Go (`v2`)
* **Conversational Liaison**: Root reasoning loop implemented using `llmagent.New(...)` backed by `openaimodel.NewModel` connecting to Gemma 4 26B on vLLM.
* **REST & SSE Server**: Out-of-the-box streaming and session management via `adkrest.NewServer` mounted at `/api/`.
* **Zero Boilerplate**: Eliminated ~2,600 lines of custom Swagger generators, hand-rolled HTTP multiplexers, and bespoke JSON-RPC layers.

### 2. Heterogeneous AMD Hardware Execution
* **AMD XDNA 2 NPU Worker (`onnx_goworker` on `:8001`)**:
  * Pinned to a single OS thread via `runtime.LockOSThread()`.
  * Serial queue (`batch = 1`) with hardware warmup on startup.
  * Hard 8,192 token context limit check with fast-fail `HTTP 413 Payload Too Large`.
  * Preserved `/v1/completions` for instant tab autocomplete in VS Code Continue.
* **Context-Aware Worker Router**:
  * $\le$ 8,192 tokens $\rightarrow$ routed to local energy-efficient NPU.
  * \> 8,192 tokens $\rightarrow$ routed to desktop Radeon RX 9070XT GPU worker.
  * **Auto-Splitting on GPU Offline**: If remote GPU is offline or NPU returns HTTP 413, the task is immediately escalated to the Project Manager Hat (`ActionSplit`) to be spliced into smaller sub-tasks that fit the local 8k window.

### 3. Core Engine & Kahn's Topological DAG Scheduler
* **Single-Writer Actor State Machine**: All mutable workflow state is owned by a single actor goroutine over `chan any`.
* **Dynamic Graph Splicing**: Tasks that fail or exceed context limits are split into sub-tasks. The parent task becomes a join node in Kahn's DAG, preserving downstream dependencies.
* **Strict Quality Gates**: The Reviewer Hat deterministically evaluates outputs against verifiable acceptance criteria before permitting downstream tasks to execute.

### 4. Zen 5 Local RAG Cluster
* **Dense Embedding**: `llama-embed` running `nomic-embed-text-v1.5.Q8_0` with AVX-512 acceleration.
* **Cross-Encoder Reranker**: `llama-rerank` running `bge-reranker-large-Q8_0`.
* **Vector Store**: High-performance local Qdrant instance.

---

## Quickstart

### Prerequisites
- Go 1.24+ (or Go 1.26+)
- Docker & Docker Compose with AMD ROCm / Ryzen AI support

### Running Locally

```bash
# Clone and build static binary
cd orchestrator
go build -o /tmp/orchestrator .

# Run with full stack endpoints
/tmp/orchestrator \
  -port 8080 \
  -lrm-url http://localhost:8000 \
  -worker-url http://localhost:8001 \
  -embed-url http://localhost:8082 \
  -rerank-url http://localhost:8083 \
  -qdrant-url http://localhost:6333
```

### Running with Docker Compose

From the root of `local_ai_stack`:

```bash
# Build and ignite the orchestrator container
docker compose up -d --build orchestrator
```

### Running Tests

```bash
# Run all unit tests across engine, agent, tasks, and rag
go test -count=1 ./...
```

---

## ADK Tools & Endpoints

### ADK Tools (Function Calling)

| Tool | Parameters | Description |
| :--- | :--- | :--- |
| `draft_plan` | `title`, `objective`, `project_contract`, `epics` | Validates acyclic DAG plan, `ProjectContract`, and 5-Minute MR atomicity rules, registering a draft awaiting approval. |
| `approve_plan` | `plan_id` | Approves a validated draft and launches DAG execution with 1-Epic Lookahead pipelining across the GPU fleet. |
| `get_plan_status` | `plan_id` | Inspects real-time execution status, leaf tasks, retries, and generated artifacts. |
| `get_execution_status` | `plan_id`, `wait_seconds` | Long-polls execution status (`wait_seconds` clamped to prevent spin-polling). |
| `update_task` | `plan_id`, `task_id`, ... | Updates or remediates a task before or during execution. |
| `list_workers` | *(none)* | Queries registered hardware workers, weights, context ceilings, and telemetry. |
| `rag_search` | `query`, `collection`, `top_k` | Runs vector search with cross-encoder reranking over local documentation and code. |
| `ingest_file` | `path`, `collection` | Ingests a local file into the Qdrant RAG collection. |

> **MCP SSE Server:** The same orchestrator toolset is exposed via `/mcp/sse` and `/mcp/messages` using the `strix_orchestrator_*` namespace.

### REST & Proxy Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/v1/chat/completions` | `POST` | Smart Gateway Proxy: strips reasoning blocks, compacts history across tool-call boundaries, and offloads >32KB attachments to `/data`. |
| `/api/*` | `GET`, `POST` | ADK REST & SSE Streaming protocol for client applications. |
| `/api/v1/workers` | `GET`, `POST` | Lists or registers remote GPU worker nodes (with optional `weight` for surge routing). |
| `/api/v1/plans/{planID}` | `GET` | Returns real-time plan state and task graph status. |
| `/api/v1/plans/{planID}/artifacts` | `GET` | Returns materialized artifacts for a plan. |
| `/api/v1/plans/{planID}/pause` | `POST` | Pauses execution of an active plan. |
| `/api/v1/plans/{planID}/resume` | `POST` | Resumes a paused plan. |
| `/api/v1/plans/{planID}/clarify` | `POST` | Submits human clarification to unblock a paused task and redirect downstream joins. |
| `/mcp/sse`, `/mcp/messages` | `GET`, `POST` | MCP SSE transport for external agent clients. |
| `/healthz` | `GET` | Health check (`{"status":"ok","framework":"google-adk-v2"}`). |

---

## Project Structure

```
orchestrator/
├── main.go                     # Entrypoint: ADK REST server, Gateway Proxy, MCP SSE, WorkerRouter
├── agent/
│   ├── chat.go                 # Root Conversational Liaison Agent (llmagent.New)
│   ├── mcp.go                  # MCP SSE server exposing strix_orchestrator_* tools
│   └── tools.go                # ADK Function Tools (draft_plan, approve_plan, get_execution_status, rag_search, etc.)
├── gateway/
│   └── proxy.go                # Smart Gateway Proxy (/v1/chat/completions compaction, offloading, SSE feed)
├── engine/
│   ├── dag.go                  # Kahn's topological scheduler, cycle & 5-Minute MR atomicity validator
│   ├── orchestrator.go         # Actor loop, 1-Epic Lookahead, Reviewer priority lane, JoinNode & Go gates
│   ├── worker_router.go        # Weight-aware surge dispatch, Attempt 3+ escalation, remote failover
│   └── types.go                # Plan, ProjectContract, Task, and Actor Event definitions
├── llm/
│   ├── client.go               # LLMClient interface & transport abstraction
│   ├── lrm.go                  # Multi-hat persona engine (Planner, Tech Lead, Reviewer, PM hats)
│   ├── schema.go               # Structured plan, ProjectContract, reconcile & remediation schemas
│   └── mock.go                 # Deterministic offline mock for millisecond unit tests
├── rag/
│   └── client.go               # Zen 5 Embedding, Reranking, and Qdrant vector client
├── tasks/
│   ├── registry.go             # TaskHandler interface & thread-safe registry
│   ├── codegen.go              # Raw fenced-block CodeGenHandler with Emit-or-Reject BLOCKED handling
│   ├── go_syntax_gate.go       # 0ms Go syntax repair, cumulative go vet/test gate & go/ast export diff
│   ├── extract.go              # Leaf text extraction handler
│   └── rag.go                  # Ingestion & search task handlers
└── builder/
    ├── Dockerfile              # Multi-stage static FROM scratch container (~13MB)
    └── Makefile.golang         # Go build, static binary, test, coverage, and Docker targets (-> builder/bin/)
```

---

## License

This project is licensed under the terms of the [MIT License](LICENSE).
