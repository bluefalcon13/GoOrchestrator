package gateway

import (
	"context"
	"fmt"
	"go-orchestrator/engine"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func newTestGateway(t *testing.T, maxInline, maxLocalTool, maxOrchTool int) (*ProxyGateway, string) {
	t.Helper()
	tmpDir := t.TempDir()
	gw, err := NewProxyGateway(GatewayConfig{
		TargetBaseURL:     "http://localhost:8000",
		DataDir:           tmpDir,
		MaxInlineBytes:    maxInline,
		MaxLocalToolBytes: maxLocalTool,
		MaxOrchToolBytes:  maxOrchTool,
		HeadPreviewLines:  5,
		MaxHistoryTurns:   100,
	})
	if err != nil {
		t.Fatalf("NewProxyGateway failed: %v", err)
	}
	return gw, tmpDir
}

func TestProxy_SystemAndAssistant_Untouched(t *testing.T) {
	gw, tmpDir := newTestGateway(t, 100, 100, 100)

	bigSys := strings.Repeat("You are an AI coding assistant with many rules and tool schemas.\n", 20)
	bigAsst := strings.Repeat("Sure, here is a long detailed architectural explanation.\n", 20)

	raw := map[string]any{
		"messages": []any{
			map[string]any{"role": "system", "content": bigSys},
			map[string]any{"role": "developer", "content": bigSys},
			map[string]any{"role": "assistant", "content": bigAsst},
		},
	}

	if gw.processRequestPayload(raw) {
		t.Fatalf("expected system, developer, and assistant messages to remain unmodified")
	}

	msgs := raw["messages"].([]any)
	if msgs[0].(map[string]any)["content"] != bigSys {
		t.Errorf("system prompt was altered")
	}
	if msgs[2].(map[string]any)["content"] != bigAsst {
		t.Errorf("assistant message was altered")
	}

	entries, _ := os.ReadDir(tmpDir)
	if len(entries) != 0 {
		t.Errorf("expected nothing written to disk, got %d files", len(entries))
	}
}

func TestProxy_MultiPartUser_LargeRAGUpload(t *testing.T) {
	gw, tmpDir := newTestGateway(t, 200, 200, 500)

	logBody := strings.Repeat("2026-10-11 [Error] <Subsumption> Failed to create variable List\n", 10)
	raw := map[string]any{
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "text", "text": "<task>please upload 'game.log' to RAG for analysis</task>"},
					map[string]any{"type": "text", "text": fmt.Sprintf("<file_content path=\"c:\\Users\\test\\game.log\">\n%s</file_content>", logBody)},
				},
			},
		},
	}

	if !gw.processRequestPayload(raw) {
		t.Fatalf("expected payload to be modified")
	}

	parts := raw["messages"].([]any)[0].(map[string]any)["content"].([]any)
	part1 := parts[1].(map[string]any)["text"].(string)

	if strings.Contains(part1, "<file_content") || strings.Contains(part1, "Failed to create variable") {
		t.Errorf("expected raw file body to be stripped, got: %s", part1)
	}
	if !strings.Contains(part1, "strix_orchestrator_ingest_file") || !strings.Contains(part1, `file_path="c:\\Users\\test\\game.log"`) {
		t.Errorf("expected orchestrator ingest instructions with originalPath, got: %s", part1)
	}

	saved, err := os.ReadFile(filepath.Join(tmpDir, "game.log"))
	if err != nil {
		t.Fatalf("expected /data/game.log to be cached: %v", err)
	}
	if !strings.Contains(string(saved), "Failed to create variable") {
		t.Errorf("unexpected cached file contents: %q", string(saved))
	}
}

func TestProxy_MultiPartUser_SmallRAGUpload_CachedAndInline(t *testing.T) {
	gw, tmpDir := newTestGateway(t, 1024, 1024, 2048)

	smallErrs := "Line 1 [Error] DuplicatedItemPorts\nLine 2 [Error] DGS 30013\n"
	raw := map[string]any{
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "text", "text": "upload @errors.log to RAG"},
					map[string]any{"type": "text", "text": fmt.Sprintf("<file_content path=\"c:\\Users\\test\\errors.log\">%s</file_content>", smallErrs)},
				},
			},
		},
	}

	if !gw.processRequestPayload(raw) {
		t.Fatalf("expected small RAG upload to append orchestrator cache note")
	}

	parts := raw["messages"].([]any)[0].(map[string]any)["content"].([]any)
	part1 := parts[1].(map[string]any)["text"].(string)

	if !strings.Contains(part1, smallErrs) {
		t.Errorf("expected small file content to stay inline, got: %s", part1)
	}
	if !strings.Contains(part1, "[Orchestrator Cache Ready: errors.log cached on server") {
		t.Errorf("expected Orchestrator Cache Ready note, got: %s", part1)
	}

	saved, err := os.ReadFile(filepath.Join(tmpDir, "errors.log"))
	if err != nil {
		t.Fatalf("expected small file errors.log to be cached to disk for RAG: %v", err)
	}
	if string(saved) != smallErrs {
		t.Errorf("cached content mismatch: got %q, want %q", string(saved), smallErrs)
	}
}

func TestProxy_MultiPartUser_SmallLocalRefactor_UntouchedEvenWithKeywordsInFile(t *testing.T) {
	gw, tmpDir := newTestGateway(t, 1024, 1024, 2048)

	// Source file itself mentions "rag", "orchestrator", "ingest", "index" — must NOT falsely trigger RAG mode!
	codeBody := "package handler\n// rag orchestrator ingest index qdrant\nfunc RefactorMe() int { return 42 }\n"
	origTag := fmt.Sprintf("<file_content path='c:\\repo\\handler.go'>%s</file_content>", codeBody)
	raw := map[string]any{
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "text", "text": "read @handler.go and refactor it to accept a context"},
					map[string]any{"type": "text", "text": origTag},
				},
			},
		},
	}

	if gw.processRequestPayload(raw) {
		t.Fatalf("expected small local refactor request to pass through untouched")
	}

	parts := raw["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if parts[1].(map[string]any)["text"] != origTag {
		t.Errorf("file content tag was unexpectedly modified")
	}

	if _, err := os.Stat(filepath.Join(tmpDir, "handler.go")); !os.IsNotExist(err) {
		t.Errorf("expected small local refactor NOT to write to /data")
	}
}

func TestProxy_MultiPartUser_LargeLocalRefactor_LocalFirstRef(t *testing.T) {
	gw, tmpDir := newTestGateway(t, 100, 100, 500)

	var lines []string
	for i := 1; i <= 20; i++ {
		lines = append(lines, fmt.Sprintf("func fn%d() int { return %d }", i, i))
	}
	bigGo := strings.Join(lines, "\n")

	raw := map[string]any{
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "text", "text": "read @huge.go and refactor it"},
					map[string]any{"type": "text", "text": fmt.Sprintf("<file_content path=\"c:\\repo\\huge.go\">%s</file_content>", bigGo)},
				},
			},
		},
	}

	if !gw.processRequestPayload(raw) {
		t.Fatalf("expected large local file to be offloaded")
	}

	part1 := raw["messages"].([]any)[0].(map[string]any)["content"].([]any)[1].(map[string]any)["text"].(string)
	if strings.Contains(part1, "/data/") || strings.Contains(part1, "strix_orchestrator_ingest_file") {
		t.Errorf("local-first reference must NOT mention /data/ or orchestrator ingest: %s", part1)
	}
	if !strings.Contains(part1, "Original Path: c:\\repo\\huge.go") || !strings.Contains(part1, "read_file") {
		t.Errorf("expected local-first reference with Original Path and read_file hint, got: %s", part1)
	}
	if !strings.Contains(part1, "[Head preview (first 5 lines)]:") || !strings.Contains(part1, "func fn1()") {
		t.Errorf("expected 5-line head preview in local-first reference, got: %s", part1)
	}
	if strings.Contains(part1, "func fn20()") {
		t.Errorf("expected tail lines beyond HeadPreviewLines to be omitted")
	}

	// Silently cached for potential follow-up Turn-2 RAG request
	if _, err := os.Stat(filepath.Join(tmpDir, "huge.go")); err != nil {
		t.Errorf("expected silent background cache of large file at huge.go: %v", err)
	}
}

func TestProxy_CrossTurnIntentShift(t *testing.T) {
	gw, tmpDir := newTestGateway(t, 50, 50, 200)

	bigErrs := strings.Repeat("ERROR timeout on shard 12\n", 10)
	raw := map[string]any{
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "text", "text": "look at this log"},
					map[string]any{"type": "text", "text": fmt.Sprintf("<file_content path=\"c:\\logs\\errors.log\">%s</file_content>", bigErrs)},
				},
			},
			map[string]any{
				"role":    "assistant",
				"content": "It looks quite large, what would you like to do with it?",
			},
			map[string]any{
				"role":    "user",
				"content": "actually upload errors.log to RAG",
			},
		},
	}

	if !gw.processRequestPayload(raw) {
		t.Fatalf("expected Turn-1 attachment to be updated based on Turn-2 RAG intent")
	}

	turn1Part1 := raw["messages"].([]any)[0].(map[string]any)["content"].([]any)[1].(map[string]any)["text"].(string)
	if !strings.Contains(turn1Part1, "strix_orchestrator_ingest_file") {
		t.Errorf("expected Turn-1 reference to switch to orchestrator instructions due to Turn-2 intent, got: %s", turn1Part1)
	}
	if _, err := os.Stat(filepath.Join(tmpDir, "errors.log")); err != nil {
		t.Errorf("expected errors.log cached on disk: %v", err)
	}
}

func TestProxy_ToolResponses_ToolCallIDResolution(t *testing.T) {
	gw, tmpDir := newTestGateway(t, 50, 100, 300)

	// 1) Seed an authoritative /data/errors.log first
	origLog := "clean original content\n"
	if err := os.WriteFile(filepath.Join(tmpDir, "errors.log"), []byte(origLog), 0644); err != nil {
		t.Fatal(err)
	}

	// Build Cline local read_file JSON response (> MaxLocalToolBytes = 100)
	clineRead := fmt.Sprintf(`[{"query":"errors.log","result":%q,"success":true}]`, strings.Repeat("  1 | line-numbered snippet\n", 15))
	// Orchestrator rag_search medium response (between MaxInlineBytes=50 and MaxOrchToolBytes=300) -> untouched!
	orchMed := strings.Repeat("[1] Score: 0.91 | error line\n", 6) // ~174 bytes
	// Orchestrator rag_search oversized response (> MaxOrchToolBytes=300) -> truncated cleanly!
	orchHuge := strings.Repeat("[1] Score: 0.91 | very long error line here\n", 15) // ~660 bytes

	raw := map[string]any{
		"messages": []any{
			map[string]any{
				"role": "assistant",
				"tool_calls": []any{
					map[string]any{"id": "call_local_1", "function": map[string]any{"name": "read_file"}},
					map[string]any{"id": "call_orch_med", "function": map[string]any{"name": "go-orchestrator__strix_orchestrator_rag_search"}},
					map[string]any{"id": "call_orch_huge", "function": map[string]any{"name": "strix_orchestrator_rag_search"}},
				},
			},
			map[string]any{"role": "tool", "tool_call_id": "call_local_1", "content": clineRead},
			map[string]any{"role": "tool", "tool_call_id": "call_orch_med", "content": orchMed},
			map[string]any{"role": "tool", "tool_call_id": "call_orch_huge", "content": orchHuge},
		},
	}

	if !gw.processRequestPayload(raw) {
		t.Fatalf("expected oversized tool responses to be processed")
	}

	msgs := raw["messages"].([]any)

	// Local read_file: omitted cleanly, does NOT clobber /data/errors.log
	localToolOut := msgs[1].(map[string]any)["content"].(string)
	if !strings.Contains(localToolOut, "Local Tool Output: errors.log") || !strings.Contains(localToolOut, "[Tool output omitted/truncated") {
		t.Errorf("expected local tool truncation preview for errors.log, got: %s", localToolOut)
	}
	diskData, _ := os.ReadFile(filepath.Join(tmpDir, "errors.log"))
	if string(diskData) != origLog {
		t.Errorf("local read_file overwrote authoritative /data/errors.log! got: %q", string(diskData))
	}

	// Medium orchestrator rag_search (> MaxInlineBytes, <= MaxOrchToolBytes): MUST remain untouched!
	medOut := msgs[2].(map[string]any)["content"].(string)
	if medOut != orchMed {
		t.Errorf("medium orchestrator rag_search output should pass through untouched, got: %s", medOut)
	}

	// Huge orchestrator rag_search (> MaxOrchToolBytes): cleanly truncated, NO /data write, NO RAG loop suggestion
	hugeOut := msgs[3].(map[string]any)["content"].(string)
	if !strings.Contains(hugeOut, "Reduce top_k or refine query") || strings.Contains(hugeOut, "Use strix_orchestrator_rag_search") {
		t.Errorf("unexpected truncation message for oversized orchestrator tool: %s", hugeOut)
	}
}

func TestProxy_HashDedup_And_DeterministicFallback_And_UTF16(t *testing.T) {
	gw, tmpDir := newTestGateway(t, 40, 40, 200)

	// UTF-16LE BOM + null-padded raw file inside <file_content>
	utf16Body := "\xff\xfe<\x002\x000\x002\x006\x00>\x00 " + strings.Repeat("A\x00B\x00C\x00", 20)
	makePayload := func() map[string]any {
		return map[string]any{
			"messages": []any{
				map[string]any{
					"role": "user",
					"content": []any{
						map[string]any{"type": "text", "text": "upload to RAG"},
						map[string]any{"type": "text", "text": fmt.Sprintf("<file_content path=\"c:\\win\\ps.log\">%s</file_content>", utf16Body)},
					},
				},
			},
		}
	}

	// First turn writes /data/ps.log cleanly without BOM/nulls
	gw.processRequestPayload(makePayload())
	savedPath := filepath.Join(tmpDir, "ps.log")
	cleaned, err := os.ReadFile(savedPath)
	if err != nil {
		t.Fatalf("expected ps.log to exist: %v", err)
	}
	if strings.ContainsRune(string(cleaned), '\x00') || !strings.HasPrefix(string(cleaned), "<2026> ") {
		t.Errorf("expected cleaned UTF-8 without BOM/nulls, got: %q", string(cleaned))
	}

	// Move mtime into the past, re-run with identical payload -> must NOT rewrite file!
	past := time.Date(2020, 1, 1, 0, 0, 0, 0, time.UTC)
	if err := os.Chtimes(savedPath, past, past); err != nil {
		t.Fatal(err)
	}
	gw.processRequestPayload(makePayload())
	info, err := os.Stat(savedPath)
	if err != nil {
		t.Fatal(err)
	}
	if !info.ModTime().Equal(past) {
		t.Errorf("expected hash dedup to skip rewriting unchanged file (mtime changed from %v to %v)", past, info.ModTime())
	}

	// Raw fallback with orchestrator intent uses deterministic intercepted_<hash>.txt
	// Test both re-processing the slimmed payload (idempotency) and processing a fresh duplicate turn (hash dedup).
	makeRawFallback := func() map[string]any {
		return map[string]any{
			"messages": []any{
				map[string]any{"role": "user", "content": "Please ingest this raw dump into RAG:\n" + strings.Repeat("log line\n", 15)},
			},
		}
	}
	payload1 := makeRawFallback()
	gw.processRequestPayload(payload1)
	gw.processRequestPayload(payload1) // idempotency on already-slimmed message
	gw.processRequestPayload(makeRawFallback()) // deterministic filename on fresh resend

	matches, _ := filepath.Glob(filepath.Join(tmpDir, "intercepted_*.txt"))
	if len(matches) != 1 {
		t.Errorf("expected exactly 1 deterministic intercepted_<hash>.txt file across 3 calls, got %d: %v", len(matches), matches)
	}
}

func TestProxy_ContinueMarkdownFence_PreservesPromptAndCachesLargeLog(t *testing.T) {
	gw, tmpDir := newTestGateway(t, 120, 120, 300)

	logBody := strings.Repeat("2026-11-20 [Error] <Mission> Contract state desync detected\n", 10)
	userPrompt := "develop a plan to create a go program that will analyze log files similar to @game.log\nkey features:\n- categorizations\n- contract tracing"
	combinedMsg := fmt.Sprintf("```C:\\Users\\test\\game.log (1-500)\n%s\n```\n\n%s", logBody, userPrompt)

	raw := map[string]any{
		"messages": []any{
			map[string]any{"role": "user", "content": combinedMsg},
		},
	}

	if !gw.processRequestPayload(raw) {
		t.Fatalf("expected Continue fenced log attachment to be intercepted")
	}

	rewritten := raw["messages"].([]any)[0].(map[string]any)["content"].(string)
	if !strings.Contains(rewritten, userPrompt) {
		t.Errorf("expected trailing user prompt to be preserved intact, got:\n%s", rewritten)
	}
	if !strings.Contains(rewritten, "strix_orchestrator_ingest_file") || !strings.Contains(rewritten, `file_path="C:\\Users\\test\\game.log"`) {
		t.Errorf("expected orchestrator ingest instruction for large .log fence, got:\n%s", rewritten)
	}
	if strings.Contains(rewritten, "Contract state desync detected") {
		t.Errorf("expected raw log body to be replaced by reference, got:\n%s", rewritten)
	}
	if _, err := os.Stat(filepath.Join(tmpDir, "game.log")); err != nil {
		t.Errorf("expected game.log to be cached in %s: %v", tmpDir, err)
	}
}

func TestProxy_HistoricalThinking_Stripped(t *testing.T) {
	gw, _ := newTestGateway(t, 200, 200, 500)

	histThought := "<thought>\nI am debating how to write this Go struct.\nIt needs timestamps and metadata.\n</thought>\n"
	answer := "Here is the completed LogEntry struct in Go."
	lastThought := "<thought>\nActive thinking step in progress...\n</thought>\n"

	raw := map[string]any{
		"messages": []any{
			map[string]any{"role": "user", "content": "hello"},
			map[string]any{
				"role":              "assistant",
				"content":           histThought + answer,
				"reasoning_content": "extra thinking metadata",
				"reasoning":         "vllm gemma4 reasoning trace",
			},
			map[string]any{"role": "user", "content": "status check"},
			map[string]any{
				"role":      "assistant",
				"content":   lastThought + "in-flight response",
				"reasoning": "active vllm reasoning trace",
			},
		},
	}

	if !gw.processRequestPayload(raw) {
		t.Fatalf("expected historical thinking to be stripped")
	}

	msgs := raw["messages"].([]any)
	histAsst := msgs[1].(map[string]any)

	// Reasoning content should be stripped from historical assistant turn
	if _, exists := histAsst["reasoning_content"]; exists {
		t.Errorf("expected reasoning_content to be deleted from historical assistant turn")
	}
	if _, exists := histAsst["reasoning"]; exists {
		t.Errorf("expected reasoning to be deleted from historical assistant turn")
	}

	// Historical content should contain only the answer
	content := histAsst["content"].(string)
	if strings.Contains(content, "<thought>") || strings.Contains(content, "debating how to write") {
		t.Errorf("expected <thought> block to be stripped, got:\n%s", content)
	}
	if !strings.Contains(content, answer) {
		t.Errorf("expected answer to be preserved, got:\n%s", content)
	}

	// Last assistant turn should NOT have its in-flight thought stripped
	lastAsst := msgs[3].(map[string]any)
	lastContent := lastAsst["content"].(string)
	if !strings.Contains(lastContent, "<thought>") {
		t.Errorf("expected last in-flight assistant message thought to be preserved")
	}
	if _, exists := lastAsst["reasoning"]; !exists {
		t.Errorf("expected last in-flight assistant message reasoning to be preserved")
	}
}

func TestProxy_RollingCompaction_ToolCallBoundarySafe(t *testing.T) {
	tmpDir := t.TempDir()
	gw, err := NewProxyGateway(GatewayConfig{
		TargetBaseURL:   "http://localhost:8000",
		DataDir:         tmpDir,
		MaxHistoryTurns: 10, // Compaction triggers above 10 messages
	})
	if err != nil {
		t.Fatalf("NewProxyGateway failed: %v", err)
	}

	// Build a 16-message conversation with tool calls
	messages := []any{
		map[string]any{"role": "system", "content": "You are a senior engineer."},
		map[string]any{"role": "user", "content": "Turn 1: analyze log files"},
		map[string]any{"role": "assistant", "content": "Turn 1 answer"},
		map[string]any{"role": "user", "content": "Turn 2: define struct"},
		map[string]any{"role": "assistant", "content": "Turn 2 answer"},
		map[string]any{"role": "user", "content": "Turn 3: parse regex"},
		map[string]any{"role": "assistant", "content": "Turn 3 answer"},
		map[string]any{"role": "user", "content": "Turn 4: streaming reader"},
		map[string]any{"role": "assistant", "content": "Turn 4 answer"},
		map[string]any{"role": "user", "content": "Turn 5: check workers"},
		map[string]any{
			"role": "assistant",
			"tool_calls": []any{
				map[string]any{
					"id":   "call_123",
					"type": "function",
					"function": map[string]any{
						"name":      "strix_orchestrator_list_workers",
						"arguments": "{}",
					},
				},
			},
		},
		map[string]any{
			"role":         "tool",
			"name":         "strix_orchestrator_list_workers",
			"tool_call_id": "call_123",
			"content":      `[{"id":"gpu-local","type":"gpu"}]`,
		},
		map[string]any{"role": "assistant", "content": "Workers verified."},
		map[string]any{"role": "user", "content": "Turn 7: draft plan"},
		map[string]any{"role": "assistant", "content": "Plan drafted."},
		map[string]any{"role": "user", "content": "Turn 8: approve plan"},
	}

	raw := map[string]any{
		"messages": messages,
	}

	if !gw.processRequestPayload(raw) {
		t.Fatalf("expected 16 messages to trigger rolling compaction")
	}

	compacted := raw["messages"].([]any)
	if len(compacted) >= len(messages) {
		t.Fatalf("expected compacted messages count (%d) to be less than original (%d)", len(compacted), len(messages))
	}

	// Verify System prompt is preserved at index 0
	firstMsg := compacted[0].(map[string]any)
	if firstMsg["role"] != "system" || firstMsg["content"] != "You are a senior engineer." {
		t.Errorf("system prompt was not preserved at index 0: %v", firstMsg)
	}

	// Verify Historical summary is at index 1
	summaryMsg := compacted[1].(map[string]any)
	if summaryMsg["role"] != "user" || !strings.Contains(summaryMsg["content"].(string), "<HISTORICAL_CONTEXT_SUMMARY>") {
		t.Errorf("expected <HISTORICAL_CONTEXT_SUMMARY> at index 1, got: %v", summaryMsg)
	}

	// Verify tool-call boundary: tool response cannot exist without assistant tool_calls
	for idx, m := range compacted {
		mMap := m.(map[string]any)
		if mMap["role"] == "tool" {
			prevMap := compacted[idx-1].(map[string]any)
			if prevMap["role"] != "assistant" || prevMap["tool_calls"] == nil {
				t.Fatalf("tool message at index %d has no preceding assistant tool_calls message!", idx)
			}
		}
	}
}

func TestProxy_StreamingLiveFeed_HoldsStreamAndEmitsTaskUpdates(t *testing.T) {
	// 1. Mock upstream vLLM server that outputs an initial completion chunk and [DONE]
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, "data: {\"id\":\"chatcmpl-100\",\"choices\":[{\"delta\":{\"content\":\"Plan plan-stream-test is approved and executing.\"},\"finish_reason\":null}]}\n\n")
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer upstream.Close()

	// 2. Mock plan progression: starts Running with TASK_001_A, then completes
	mockPlan := &engine.PlanNode{
		ID:     "plan-stream-test",
		Title:  "Stream Test Plan",
		Status: engine.PlanStatusRunning,
		Epics: []*engine.EpicNode{
			{
				ID: "EPIC_001",
				Stories: []*engine.StoryNode{
					{
						ID: "STORY_001",
						Tasks: []*engine.TaskNode{
							{
								ID:        "TASK_001_A",
								Title:     "Streaming Task Alpha",
								Status:    engine.StatusRunning,
								Attempts:  1,
								LastScore: 0,
							},
						},
					},
				},
			},
		},
	}

	callCount := 0
	gw, err := NewProxyGateway(GatewayConfig{
		TargetBaseURL: upstream.URL,
		DataDir:       t.TempDir(),
		PlanQuery: func(ctx context.Context, planID string) (*engine.PlanNode, bool) {
			if planID != "plan-stream-test" {
				return nil, false
			}
			callCount++
			if callCount >= 2 {
				mockPlan.Epics[0].Stories[0].Tasks[0].Status = engine.StatusCompleted
				mockPlan.Epics[0].Stories[0].Tasks[0].LastScore = 1.0
				mockPlan.Status = engine.PlanStatusCompleted
			}
			return mockPlan, true
		},
	})
	if err != nil {
		t.Fatalf("failed to create gateway: %v", err)
	}

	mux := http.NewServeMux()
	gw.RegisterRoutes(mux)
	proxyServer := httptest.NewServer(mux)
	defer proxyServer.Close()

	// 3. Make streaming request to the proxy gateway
	reqBody := `{"stream": true, "messages": [{"role": "user", "content": "approve plan-stream-test"}]}`
	req, err := http.NewRequest("POST", proxyServer.URL+"/v1/chat/completions", strings.NewReader(reqBody))
	if err != nil {
		t.Fatalf("request create failed: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	defer resp.Body.Close()

	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read response failed: %v", err)
	}
	bodyStr := string(bodyBytes)

	// Verify the original LLM response is preserved
	if !strings.Contains(bodyStr, "Plan plan-stream-test is approved and executing.") {
		t.Errorf("expected original LLM response in stream, got:\n%s", bodyStr)
	}

	// Verify the Live Orchestrator Worker Feed header was injected
	if !strings.Contains(bodyStr, "Live Orchestrator Worker Feed") {
		t.Errorf("expected Live Orchestrator Worker Feed header in stream, got:\n%s", bodyStr)
	}

	// Verify the task completion milestone was streamed
	if !strings.Contains(bodyStr, "TASK_001_A") || !strings.Contains(bodyStr, "COMPLETED") || !strings.Contains(bodyStr, "Score: 1.0") {
		t.Errorf("expected TASK_001_A completion in stream, got:\n%s", bodyStr)
	}

	// Verify the final [DONE] event terminates the stream
	if !strings.HasSuffix(strings.TrimSpace(bodyStr), "data: [DONE]") {
		t.Errorf("expected stream to terminate with data: [DONE], got tail:\n%s", bodyStr[len(bodyStr)-50:])
	}
}
