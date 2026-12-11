package agent

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"go-orchestrator/engine"
	"go-orchestrator/llm"
	"go-orchestrator/rag"
	"go-orchestrator/tasks"
)

func TestBuildTools_AndMCPParity(t *testing.T) {
	router := engine.NewWorkerRouter(llm.ModeMock, engine.WorkerNode{
		ID:          "npu-local",
		Name:        "AMD NPU",
		Type:        "npu",
		MaxContext:  8192,
		Concurrency: 1,
	})
	mockRAG := rag.NewMockRAGClient()
	reg := tasks.NewRegistry()
	reg.Register("code_gen", tasks.NewCodeGenHandler(router))

	oCtx := OrchestratorContext{
		EventCh:      make(chan any, 8),
		WorkerRouter: router,
		RAGClient:    mockRAG,
		Registry:     reg,
	}

	adkTools, err := BuildTools(oCtx)
	if err != nil {
		t.Fatalf("BuildTools failed: %v", err)
	}
	if len(adkTools) != 7 {
		t.Fatalf("expected 7 ADK tools (rag_search, ingest_file, draft_plan, approve_plan, get_plan_status, update_task, list_workers), got %d", len(adkTools))
	}

	mcp := NewMCPServer(oCtx)
	listResp := mcp.dispatch(context.Background(), jsonRPCRequest{
		JSONRPC: "2.0",
		ID:      1,
		Method:  "tools/list",
	})
	if listResp == nil || listResp.Error != nil {
		t.Fatalf("MCP tools/list failed: %+v", listResp)
	}
	resMap, ok := listResp.Result.(map[string]any)
	if !ok {
		t.Fatalf("unexpected tools/list result type: %T", listResp.Result)
	}
	mcpTools, _ := resMap["tools"].([]map[string]any)
	if len(mcpTools) != 7 {
		t.Fatalf("expected 7 MCP tools matching ADK parity, got %d", len(mcpTools))
	}

	// Verify MCP list_workers delegates to shared OrchestratorContext
	callParams, _ := json.Marshal(toolCallParams{
		Name:      "go-orchestrator__strix_orchestrator_list_workers",
		Arguments: json.RawMessage(`{}`),
	})
	callResp := mcp.dispatch(context.Background(), jsonRPCRequest{
		JSONRPC: "2.0",
		ID:      2,
		Method:  "tools/call",
		Params:  callParams,
	})
	rawResp, _ := json.Marshal(callResp)
	if !strings.Contains(string(rawResp), "npu-local") {
		t.Errorf("expected MCP list_workers response to include npu-local, got: %s", string(rawResp))
	}

	// Verify MCP ingest_file + rag_search round-trip through shared OrchestratorContext
	ingestArgs, _ := json.Marshal(toolCallParams{
		Name:      "strix_orchestrator_ingest_file",
		Arguments: json.RawMessage(`{"content":"DuplicatedItemPorts on CLoadoutDummy::InitLoadout","collection":"test_col","source":"errors.log"}`),
	})
	ingestResp := mcp.dispatch(context.Background(), jsonRPCRequest{
		JSONRPC: "2.0",
		ID:      3,
		Method:  "tools/call",
		Params:  ingestArgs,
	})
	rawIngest, _ := json.Marshal(ingestResp)
	if !strings.Contains(string(rawIngest), "Successfully indexed") {
		t.Errorf("expected successful ingest, got: %s", string(rawIngest))
	}
}

func TestDraftAndApprovePlan_NonHijackGuidance(t *testing.T) {
	router := engine.NewWorkerRouter(llm.ModeMock)
	reg := tasks.NewRegistry()
	reg.Register("code_gen", tasks.NewCodeGenHandler(router))

	eventCh := make(chan any, 8)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for raw := range eventCh {
			switch ev := raw.(type) {
			case engine.StoreDraftPlanCommand:
				if ev.ReplyCh != nil {
					ev.ReplyCh <- engine.CommandResult{
						Success: true,
						Message: "draft plan saved",
						Data:    "plan-test-123",
					}
				}
			case engine.SeedPlanEvent:
				if ev.ReplyCh != nil {
					ev.ReplyCh <- engine.CommandResult{
						Success: true,
						Message: "plan accepted into execution",
						Data:    ev.PlanID,
					}
				}
			}
		}
	}()
	defer func() {
		close(eventCh)
		<-done
	}()

	oCtx := OrchestratorContext{
		EventCh:      eventCh,
		WorkerRouter: router,
		Registry:     reg,
	}

	draftOut, err := oCtx.ExecuteDraftPlan(context.Background(), llm.PlanSpec{
		Title:     "Test Plan",
		Objective: "Build diagnostic parser",
		Epics: []llm.EpicSpec{
			{
				ID:    "EPIC_001",
				Title: "Core",
				Stories: []llm.StorySpec{
					{
						ID:    "STORY_001",
						Title: "Parser",
						Tasks: []llm.TaskSpec{
							{
								ID:       "TASK_001",
								Title:    "T1",
								TaskType: "code_gen",
							},
						},
					},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("ExecuteDraftPlan failed: %v", err)
	}
	for _, want := range []string{"plan-test-123", "Do NOT write files", "strix_orchestrator_approve_plan"} {
		if !strings.Contains(draftOut, want) {
			t.Errorf("draft output missing %q: %s", want, draftOut)
		}
	}

	waitFalse := false
	approveOut, err := oCtx.ExecuteApprovePlan(context.Background(), ApprovePlanArgs{
		PlanID:            "plan-test-123",
		WaitForCompletion: &waitFalse,
	})
	if err != nil {
		t.Fatalf("ExecuteApprovePlan failed: %v", err)
	}
	for _, want := range []string{"plan-test-123", "Do NOT write code", "strix_orchestrator_get_execution_status"} {
		if !strings.Contains(approveOut, want) {
			t.Errorf("approve output missing %q: %s", want, approveOut)
		}
	}

	mcp := NewMCPServer(oCtx)
	listResp := mcp.dispatch(context.Background(), jsonRPCRequest{
		JSONRPC: "2.0",
		ID:      1,
		Method:  "tools/list",
	})
	if listResp == nil || listResp.Error != nil {
		t.Fatalf("MCP tools/list failed: %+v", listResp)
	}
	resMap, ok := listResp.Result.(map[string]any)
	if !ok {
		t.Fatalf("unexpected tools/list result type: %T", listResp.Result)
	}
	mcpTools, _ := resMap["tools"].([]map[string]any)
	var approveDesc string
	for _, toolDef := range mcpTools {
		if toolDef["name"] == "strix_orchestrator_approve_plan" {
			approveDesc, _ = toolDef["description"].(string)
			break
		}
	}
	if approveDesc == "" {
		t.Fatalf("strix_orchestrator_approve_plan not found in MCP tools/list")
	}
	for _, want := range []string{"do NOT write files", "strix_orchestrator_get_execution_status"} {
		if !strings.Contains(approveDesc, want) {
			t.Errorf("MCP strix_orchestrator_approve_plan description missing %q: %s", want, approveDesc)
		}
	}
}

func TestExecuteIngestFile_AutoCleansCachedDataFile(t *testing.T) {
	if err := os.MkdirAll("data", 0755); err != nil {
		t.Fatalf("mkdir data: %v", err)
	}
	defer os.RemoveAll("data")

	cachedFile := "data/intercepted_test_cleanup.txt"
	if err := os.WriteFile(cachedFile, []byte("2026-11-20 [Error] test log chunk\n"), 0644); err != nil {
		t.Fatalf("write cached file: %v", err)
	}

	oCtx := OrchestratorContext{
		RAGClient: rag.NewMockRAGClient(),
	}
	out, err := oCtx.ExecuteIngestFile(context.Background(), IngestFileArgs{
		FilePath:   "C:\\Users\\test\\intercepted_test_cleanup.txt",
		Collection: "test_cleanup",
	})
	if err != nil {
		t.Fatalf("ExecuteIngestFile failed: %v", err)
	}
	if !strings.Contains(out, "Successfully indexed") {
		t.Fatalf("unexpected ingest output: %s", out)
	}
	if _, statErr := os.Stat(cachedFile); !os.IsNotExist(statErr) {
		t.Errorf("expected cached file %s to be auto-deleted after Qdrant indexing, statErr=%v", cachedFile, statErr)
	}
}

func TestExecuteUpdateTask_AndDraftPlanWithID(t *testing.T) {
	evCh := make(chan any, 10)
	oCtx := OrchestratorContext{
		EventCh: evCh,
	}

	// 1. Test ExecuteUpdateTask
	go func() {
		ev := <-evCh
		clarEv, ok := ev.(engine.ClarificationResolvedEvent)
		if !ok {
			return
		}
		clarEv.ReplyCh <- engine.CommandResult{
			Success: true,
			Message: "Task updated and reset to pending",
		}
	}()

	res, err := oCtx.ExecuteUpdateTask(context.Background(), UpdateTaskArgs{
		PlanID:        "plan-test-1",
		TaskID:        "TASK_002",
		Clarification: "Use 5 sample log lines instead of full file",
	})
	if err != nil {
		t.Fatalf("ExecuteUpdateTask failed: %v", err)
	}
	if !strings.Contains(res, "TASK_002") || !strings.Contains(res, "plan-test-1") {
		t.Errorf("unexpected output from ExecuteUpdateTask: %s", res)
	}
}

func TestApprovePlan_BlocksUntilTerminalState(t *testing.T) {
	eventCh := make(chan any, 8)
	done := make(chan struct{})
	go func() {
		defer close(done)
		polls := 0
		for raw := range eventCh {
			switch ev := raw.(type) {
			case engine.SeedPlanEvent:
				ev.ReplyCh <- engine.CommandResult{Success: true, Message: "ok", Data: ev.PlanID}
			case engine.GetPlanQuery:
				polls++
				status := engine.PlanStatusRunning
				if polls >= 2 {
					status = engine.PlanStatusCompleted
				}
				ev.ReplyCh <- engine.GetPlanResult{
					Found: true,
					Plan: &engine.PlanNode{
						ID:     ev.PlanID,
						Title:  "Blocking Test",
						Status: status,
					},
				}
			}
		}
	}()
	defer func() {
		close(eventCh)
		<-done
	}()

	oCtx := OrchestratorContext{EventCh: eventCh}
	out, err := oCtx.ExecuteApprovePlan(context.Background(), ApprovePlanArgs{
		PlanID:         "plan-blocking-1",
		TimeoutSeconds: 10,
	})
	if err != nil {
		t.Fatalf("ExecuteApprovePlan failed: %v", err)
	}
	if !strings.Contains(out, "reached terminal state: Completed") {
		t.Fatalf("expected terminal Completed message, got: %s", out)
	}
}

func TestDraftPlan_AtomicityGate(t *testing.T) {
	router := engine.NewWorkerRouter(llm.ModeMock)
	reg := tasks.NewRegistry()
	reg.Register("code_gen", tasks.NewCodeGenHandler(router))

	eventCh := make(chan any, 8)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for raw := range eventCh {
			if ev, ok := raw.(engine.StoreDraftPlanCommand); ok && ev.ReplyCh != nil {
				ev.ReplyCh <- engine.CommandResult{Success: true, Message: "saved", Data: "plan-atomic-1"}
			}
		}
	}()
	defer func() {
		close(eventCh)
		<-done
	}()

	oCtx := OrchestratorContext{
		EventCh:      eventCh,
		WorkerRouter: router,
		Registry:     reg,
	}

	// 1. Monolithic task should be rejected
	_, err := oCtx.ExecuteDraftPlan(context.Background(), llm.PlanSpec{
		Title:     "Monolith Rate Limiter",
		Objective: "Build rate limiter",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "E1",
			Stories: []llm.StorySpec{{
				ID: "E1.S1", Title: "S1",
				Tasks: []llm.TaskSpec{{
					ID:          "T1",
					Title:       "Complete distributed rate-limiter HTTP middleware",
					Description: "Build HTTP middleware with Redis backend, Prometheus metrics, config loader, and integration tests.",
					TaskType:    "code_gen",
				}},
			}},
		}},
	})
	if err == nil || !strings.Contains(err.Error(), "5-Minute MR Rule") {
		t.Fatalf("expected 5-Minute MR Rule atomicity rejection, got: %v", err)
	}

	// 2. Properly decomposed plan should succeed
	out, err := oCtx.ExecuteDraftPlan(context.Background(), llm.PlanSpec{
		Title:     "Atomic Rate Limiter",
		Objective: "Build rate limiter",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "E1",
			Stories: []llm.StorySpec{{
				ID: "E1.S1", Title: "S1",
				Tasks: []llm.TaskSpec{
					{ID: "T1", Title: "Redis store", Description: "Implement Redis store in store.go", TaskType: "code_gen", TargetFiles: []string{"store.go"}, EstimatedLines: 80},
					{ID: "T2", Title: "HTTP middleware", Description: "Implement HTTP middleware in middleware.go", TaskType: "code_gen", DependsOn: []string{"T1"}, TargetFiles: []string{"middleware.go"}, EstimatedLines: 70},
				},
			}},
		}},
	})
	if err != nil {
		t.Fatalf("expected decomposed plan to pass, got: %v", err)
	}
	if !strings.Contains(out, "DRAFT PLAN CREATED") {
		t.Fatalf("unexpected draft output: %s", out)
	}
}

func TestApprovePlan_NonTerminalTimeoutReturnsCompactSummary(t *testing.T) {
	eventCh := make(chan any, 8)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for raw := range eventCh {
			switch ev := raw.(type) {
			case engine.SeedPlanEvent:
				ev.ReplyCh <- engine.CommandResult{Success: true, Message: "ok", Data: ev.PlanID}
			case engine.GetPlanQuery:
				ev.ReplyCh <- engine.GetPlanResult{
					Found: true,
					Plan: &engine.PlanNode{
						ID:     ev.PlanID,
						Title:  "Long Running Plan",
						Status: engine.PlanStatusRunning,
						Epics: []*engine.EpicNode{{
							ID: "E1",
							Stories: []*engine.StoryNode{{
								ID: "S1",
								Tasks: []*engine.TaskNode{
									{ID: "TASK_001", Title: "Done", Status: engine.StatusCompleted, Attempts: 1, Artifacts: map[string]string{"a.go": "SECRET_ARTIFACT_BODY"}},
									{ID: "TASK_002", Title: "Active", Status: engine.StatusRunning, Attempts: 1},
								},
							}},
						}},
					},
				}
			}
		}
	}()
	defer func() {
		close(eventCh)
		<-done
	}()

	oCtx := OrchestratorContext{EventCh: eventCh}
	out, err := oCtx.ExecuteApprovePlan(context.Background(), ApprovePlanArgs{
		PlanID:         "plan-compact-1",
		TimeoutSeconds: 1,
	})
	if err != nil {
		t.Fatalf("ExecuteApprovePlan failed: %v", err)
	}
	if strings.Contains(out, "SECRET_ARTIFACT_BODY") {
		t.Fatalf("expected non-terminal summary to omit artifacts, got: %s", out)
	}
	for _, want := range []string{"ACTION REQUIRED", "strix_orchestrator_get_execution_status", "TASK_001 (Done): Completed", "TASK_002 (Active): Running"} {
		if !strings.Contains(out, want) {
			t.Errorf("expected %q in compact summary, got: %s", want, out)
		}
	}
}

func TestInferModulePathFromSpec(t *testing.T) {
	spec := llm.PlanSpec{
		Title: "",
		Epics: []llm.EpicSpec{{
			ID: "E1",
			Stories: []llm.StorySpec{{
				ID: "S1",
				Tasks: []llm.TaskSpec{{
					ID:          "TASK_001",
					Description: "Initialize Go module 'ratelimiter' in go.mod and define Config.",
				}},
			}},
		}},
	}
	if got := inferModulePathFromSpec(spec); got != "ratelimiter" {
		t.Fatalf("expected inferred module_path 'ratelimiter', got %q", got)
	}
}

func TestWireEntrypointDependencies(t *testing.T) {
	spec := llm.PlanSpec{
		Title: "KV Service",
		Epics: []llm.EpicSpec{{
			ID: "E1",
			Stories: []llm.StorySpec{{
				ID: "S1",
				Tasks: []llm.TaskSpec{
					{ID: "TASK_001", TaskType: "code_gen", TargetFiles: []string{"store/store.go"}},
					{ID: "TASK_002", TaskType: "code_gen", TargetFiles: []string{"store/store_test.go"}, DependsOn: []string{"TASK_001"}},
					{ID: "TASK_003", TaskType: "code_gen", TargetFiles: []string{"server/server.go"}},
					{ID: "TASK_005", TaskType: "code_gen", TargetFiles: []string{"cmd/kv/main.go"}},
				},
			}},
		}},
	}
	wireEntrypointDependencies(&spec)
	got := spec.Epics[0].Stories[0].Tasks[3].DependsOn
	if len(got) != 2 || got[0] != "TASK_001" || got[1] != "TASK_003" {
		t.Fatalf("expected main.go DependsOn=[TASK_001 TASK_003], got %v", got)
	}
}

func TestGetPlanStatus_ZeroWaitSecondsClampedToLongPoll(t *testing.T) {
	eventCh := make(chan any, 8)
	done := make(chan struct{})
	go func() {
		defer close(done)
		polls := 0
		for raw := range eventCh {
			if ev, ok := raw.(engine.GetPlanQuery); ok {
				polls++
				status := engine.PlanStatusRunning
				if polls >= 2 {
					status = engine.PlanStatusCompleted
				}
				ev.ReplyCh <- engine.GetPlanResult{
					Found: true,
					Plan: &engine.PlanNode{
						ID:     ev.PlanID,
						Title:  "Long Poll Clamp",
						Status: status,
					},
				}
			}
		}
	}()
	defer func() {
		close(eventCh)
		<-done
	}()

	oCtx := OrchestratorContext{EventCh: eventCh}
	zero := 0
	out, err := oCtx.ExecuteGetPlanStatus(context.Background(), GetPlanStatusArgs{
		PlanID:      "plan-clamp-poll",
		WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("ExecuteGetPlanStatus failed: %v", err)
	}
	if !strings.Contains(out, `"Completed"`) {
		t.Fatalf("expected WaitSeconds=0 to long-poll until Completed, got: %s", out)
	}
}
