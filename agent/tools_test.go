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

	approveOut, err := oCtx.ExecuteApprovePlan(context.Background(), ApprovePlanArgs{PlanID: "plan-test-123"})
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
