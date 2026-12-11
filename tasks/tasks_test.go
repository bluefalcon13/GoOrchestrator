package tasks

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"go-orchestrator/llm"
)

func TestCodeGenHandler_Execute(t *testing.T) {
	mock := llm.NewMockClient("mock-test", 0)
	handler := NewCodeGenHandler(mock)

	input := TaskInput{
		TaskID:      "T1",
		Title:       "TokenBucket",
		Description: "Implement a token bucket rate limiter in Go",
		TaskType:    "code_gen",
		Params:      json.RawMessage(`{"language":"go","package":"limiter","filename":"limiter.go"}`),
		UpstreamOutputs: map[string]string{
			"T0": "Interface: type Limiter interface { Allow() bool }",
		},
		Attempt: 1,
	}

	out, err := handler.Execute(context.Background(), input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(out.Artifacts) == 0 {
		t.Errorf("expected at least one generated artifact file")
	}

	code, exists := out.Artifacts["limiter.go"]
	if !exists {
		t.Errorf("expected limiter.go artifact to exist")
	}
	if !strings.Contains(code, "package limiter") {
		t.Errorf("expected generated code to contain 'package limiter', got:\n%s", code)
	}
}

func TestTextExtractHandler_Execute(t *testing.T) {
	mock := llm.NewMockClient("mock-test", 0)
	handler := NewTextExtractHandler(mock)

	doc := `The primary goal is to ensure high throughput and low latency.
Constraint: must not exceed 100MB of memory allocation.
The system will deliver a concurrent pipeline with automated retries.
A major risk is network partitions causing flaky connections.`

	input := TaskInput{
		TaskID:      "T2",
		Title:       "Extract Requirements",
		Description: "Extract goals and risks from the specification",
		TaskType:    "text_extract",
		Params:      json.RawMessage(`{"fields":["goals","constraints","risks"],"chunk_size":200}`),
		UpstreamOutputs: map[string]string{
			"T1": doc,
		},
		Attempt: 1,
	}

	out, err := handler.Execute(context.Background(), input)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if !strings.Contains(out.Content, "insights") {
		t.Errorf("expected JSON output containing insights, got: %s", out.Content)
	}

	var res struct {
		Insights []struct {
			Field string `json:"field"`
			Value string `json:"value"`
		} `json:"insights"`
	}
	if err := json.Unmarshal([]byte(out.Content), &res); err != nil {
		t.Fatalf("failed to decode extraction JSON: %v", err)
	}
	if len(res.Insights) == 0 {
		t.Errorf("expected extracted insights, got 0")
	}
}

func TestCheckGoArtifacts_SyntaxAndPlaceholders(t *testing.T) {
	if defects := CheckGoArtifacts(map[string]string{
		"pkg/ok.go": "package pkg\n\nimport \"ratelimiter/internal/config\"\n\nvar _ = config.Load\n",
	}, "ratelimiter"); len(defects) != 0 {
		t.Fatalf("expected 0 defects for valid Go, got: %v", defects)
	}

	if defects := CheckGoArtifacts(map[string]string{
		"pkg/broken.go": "package pkg\nfunc Broken( {",
	}, "ratelimiter"); len(defects) == 0 {
		t.Fatalf("expected syntax error defect, got 0")
	}

	if defects := CheckGoArtifacts(map[string]string{
		"pkg/nulls.go": "package pkg\nvar s = \"\x00\"",
	}, "ratelimiter"); len(defects) == 0 || !strings.Contains(defects[0], "null bytes") {
		t.Fatalf("expected null bytes defect, got: %v", defects)
	}

	if defects := CheckGoArtifacts(map[string]string{
		"pkg/placeholder.go": "package pkg\n\nimport \"your_project/config\"\n\nvar _ = config.Load\n",
	}, "ratelimiter"); len(defects) == 0 || !strings.Contains(defects[0], "forbidden placeholder import") {
		t.Fatalf("expected forbidden placeholder import defect, got: %v", defects)
	}
}

type staticLLMClient struct{ content string }

func (s staticLLMClient) Complete(context.Context, llm.CompletionRequest) (llm.CompletionResponse, error) {
	return llm.CompletionResponse{Content: s.content}, nil
}

func TestCodeGenHandler_EmitOrRejectBlocked(t *testing.T) {
	h := NewCodeGenHandler(staticLLMClient{
		content: `{"status":"blocked","missing_preconditions":["RateLimiter interface missing"]}`,
	})
	_, err := h.Execute(context.Background(), TaskInput{
		TaskID:   "T2",
		Title:    "Redis store",
		TaskType: "code_gen",
	})
	var blocked *WorkerBlockedError
	if !errors.As(err, &blocked) {
		t.Fatalf("expected WorkerBlockedError, got: %v", err)
	}
	if len(blocked.MissingPreconditions) != 1 || blocked.MissingPreconditions[0] != "RateLimiter interface missing" {
		t.Fatalf("unexpected missing preconditions: %+v", blocked.MissingPreconditions)
	}
}

func TestExtractGoExportsAndDrift(t *testing.T) {
	artifacts := map[string]string{
		"limiter/limiter.go": `package limiter

type RateLimiter interface {
	Allow(key string) bool
}

type TokenBucket struct{}

func NewTokenBucket() *TokenBucket { return &TokenBucket{} }
func (tb *TokenBucket) Allow(key string) bool { return true }
func helper() {}
`,
	}

	exports := ExtractGoExports(artifacts)
	syms := exports["limiter/limiter.go"]
	want := []string{"NewTokenBucket", "RateLimiter", "TokenBucket", "TokenBucket.Allow"}
	if len(syms) != len(want) {
		t.Fatalf("expected exports %v, got %v", want, syms)
	}
	for i := range want {
		if syms[i] != want[i] {
			t.Fatalf("export[%d] = %q, want %q (all=%v)", i, syms[i], want[i], syms)
		}
	}

	nextNoDrift := llm.EpicSpec{
		ID: "E2",
		Stories: []llm.StorySpec{{
			ID: "E2.S1",
			Tasks: []llm.TaskSpec{{
				ID:          "T2",
				Description: "Implement HTTP middleware using limiter.go and output middleware.go.",
				TargetFiles: []string{"middleware/middleware.go"},
			}},
		}},
	}
	if drifted, reason := HasContractDrift(exports, []string{"limiter/limiter.go"}, nextNoDrift, llm.ProjectContract{ModulePath: "ratelimiter"}); drifted {
		t.Fatalf("expected zero drift, got: %s", reason)
	}

	nextWithDrift := llm.EpicSpec{
		ID: "E2",
		Stories: []llm.StorySpec{{
			ID: "E2.S1",
			Tasks: []llm.TaskSpec{{
				ID:          "T2",
				Description: "Wire middleware against store_missing.go.",
				TargetFiles: []string{"middleware/middleware.go"},
			}},
		}},
	}
	if drifted, reason := HasContractDrift(exports, []string{"limiter/limiter.go"}, nextWithDrift, llm.ProjectContract{ModulePath: "ratelimiter"}); !drifted || !strings.Contains(reason, "store_missing.go") {
		t.Fatalf("expected drift mentioning store_missing.go, got drifted=%v reason=%q", drifted, reason)
	}

	if drifted, _ := HasContractDrift(map[string][]string{}, []string{"limiter/limiter.go"}, nextNoDrift, llm.ProjectContract{}); !drifted {
		t.Fatalf("expected drift when Go files exist but zero parseable exports")
	}
}

func TestCheckPackageDuplicateDeclsAndGoVet(t *testing.T) {
	// 1. Cross-file redeclaration caught in 0ms
	dupArtifacts := map[string]string{
		"ratelimiter/interface.go": "package ratelimiter\ntype Limiter interface { Allow(key string) error }\n",
		"ratelimiter/memory.go":    "package ratelimiter\ntype Limiter interface { Allow(key string) bool }\n",
	}
	defects := CheckPackageDuplicateDecls(dupArtifacts)
	if len(defects) == 0 || !strings.Contains(defects[0], "Limiter redeclared") {
		t.Fatalf("expected Limiter redeclared defect, got: %v", defects)
	}
	vetDefects := CheckGoPackageVet(dupArtifacts, "ratelimiter")
	if len(vetDefects) == 0 || !strings.Contains(vetDefects[0], "Limiter redeclared") {
		t.Fatalf("expected CheckGoPackageVet to catch Limiter redeclared, got: %v", vetDefects)
	}

	// 2. Stdlib compile/type error caught by CheckGoPackageVet
	badTypeArtifacts := map[string]string{
		"utils/clamp.go":      "package utils\nfunc ClampInt(v, min, max int) int { return v }\n",
		"utils/clamp_test.go": "package utils\nimport \"testing\"\nfunc TestClamp(t *testing.T) { _ = ClampInt(\"bad\", 0, 10) }\n",
	}
	badVet := CheckGoPackageVet(badTypeArtifacts, "utils")
	if len(badVet) == 0 || !strings.Contains(badVet[0], "go vet:") {
		t.Fatalf("expected go vet type error, got: %v", badVet)
	}

	// 3. Valid cumulative stdlib package passes
	goodArtifacts := map[string]string{
		"utils/clamp.go":      "package utils\nfunc ClampInt(v, min, max int) int { if v < min { return min }; if v > max { return max }; return v }\n",
		"utils/clamp_test.go": "package utils\nimport \"testing\"\nfunc TestClamp(t *testing.T) { if ClampInt(5, 0, 10) != 5 { t.Fatal(\"bad\") } }\n",
	}
	if okVet := CheckGoPackageVet(goodArtifacts, "utils"); len(okVet) != 0 {
		t.Fatalf("expected clean go vet on valid package, got: %v", okVet)
	}

	// 4. Uncached third-party import is tolerated gracefully (offline GOPROXY=off)
	extArtifacts := map[string]string{
		"ratelimiter/redis.go": "package ratelimiter\nimport \"github.com/redis/go-redis/v9\"\nvar _ = redis.Nil\n",
	}
	if extVet := CheckGoPackageVet(extArtifacts, "ratelimiter"); len(extVet) != 0 {
		t.Fatalf("expected uncached third-party import to be tolerated offline, got: %v", extVet)
	}

	// 5. Failing unit test assertion caught by CheckGoPackageVet's go test pass
	failingTestArtifacts := map[string]string{
		"utils/clamp.go":      "package utils\nfunc ClampInt(v, min, max int) int { return v }\n",
		"utils/clamp_test.go": "package utils\nimport \"testing\"\nfunc TestClampFail(t *testing.T) { if ClampInt(99, 0, 10) != 10 { t.Fatalf(\"got %d\", ClampInt(99, 0, 10)) } }\n",
	}
	if testDefects := CheckGoPackageVet(failingTestArtifacts, "utils"); len(testDefects) == 0 || !strings.Contains(testDefects[0], "go test:") {
		t.Fatalf("expected go test failure defect, got: %v", testDefects)
	}
}

func TestCodeGenHandler_RejectsMalformedJSONResponse(t *testing.T) {
	h := NewCodeGenHandler(staticLLMClient{
		content: `{"status":"ok","files":[{"path":"main_test.go","content":"broken`,
	})
	_, err := h.Execute(context.Background(), TaskInput{
		TaskID:   "T_008",
		Title:    "Demo test",
		TaskType: "code_gen",
	})
	if err == nil || !strings.Contains(err.Error(), "malformed JSON") {
		t.Fatalf("expected malformed JSON error instead of raw JSON artifact, got: %v", err)
	}
}

func TestCodeGenHandler_AcceptsBareFilesArray(t *testing.T) {
	h := NewCodeGenHandler(staticLLMClient{
		content: `[{"path":"a.go","language":"go","content":"package a\n"}]`,
	})
	out, err := h.Execute(context.Background(), TaskInput{
		TaskID:   "TASK_002",
		Title:    "Array response",
		TaskType: "code_gen",
	})
	if err != nil {
		t.Fatalf("expected bare JSON files array to succeed, got: %v", err)
	}
	if out.Artifacts["a.go"] != "package a\n" {
		t.Fatalf("unexpected artifacts: %+v", out.Artifacts)
	}
}

func TestCodeGenHandler_ParsesFencedFileBlocksAndBlocked(t *testing.T) {
	h := NewCodeGenHandler(staticLLMClient{
		content: "=== FILE: store/store.go ===\n```go\npackage store\n\ntype Store interface {\n\tGet(k string) (string, bool)\n}\n```\n\n=== FILE: store/store_test.go ===\n```go\npackage store\n\nimport \"testing\"\n\nfunc TestStore(t *testing.T) {\n\t_ = `raw backtick`\n}\n```\n",
	})
	out, err := h.Execute(context.Background(), TaskInput{
		TaskID:   "TASK_001",
		Title:    "Store + tests",
		TaskType: "code_gen",
	})
	if err != nil {
		t.Fatalf("expected fenced file blocks to succeed, got: %v", err)
	}
	if len(out.Artifacts) != 2 || !strings.Contains(out.Artifacts["store/store.go"], "type Store interface") || !strings.Contains(out.Artifacts["store/store_test.go"], "`raw backtick`") {
		t.Fatalf("unexpected fenced artifacts: %+v", out.Artifacts)
	}

	blockedH := NewCodeGenHandler(staticLLMClient{
		content: "BLOCKED: Store interface missing; go.mod missing",
	})
	_, bErr := blockedH.Execute(context.Background(), TaskInput{
		TaskID:   "TASK_002",
		Title:    "Server",
		TaskType: "code_gen",
	})
	var blocked *WorkerBlockedError
	if !errors.As(bErr, &blocked) || len(blocked.MissingPreconditions) != 2 {
		t.Fatalf("expected WorkerBlockedError with 2 preconditions, got: %v", bErr)
	}
}

func TestRepairGoArtifacts_FixesBraceNewline(t *testing.T) {
	arts := map[string]string{
		"store/store_test.go": "package store\n\nimport \"testing\"\n\nfunc TestFoo(t *testing.T) // comment\n{\n\tt.Log(\"ok\")\n}\n",
	}
	RepairGoArtifacts(arts)
	if defects := CheckGoArtifacts(arts, "kvservice"); len(defects) != 0 {
		t.Fatalf("expected repaired Go file to pass CheckGoArtifacts, got defects: %v\ncontent:\n%s", defects, arts["store/store_test.go"])
	}
	if !strings.Contains(arts["store/store_test.go"], "func TestFoo(t *testing.T) {") {
		t.Fatalf("expected formatted `func TestFoo(t *testing.T) {`, got:\n%s", arts["store/store_test.go"])
	}
}

func TestRepairGoArtifacts_RemovesUnusedAndAddsMissingStdlibImports(t *testing.T) {
	arts := map[string]string{
		"server/handler.go": "package server\n\nimport (\n\t\"net/http\"\n\t\"sync\"\n)\n\nfunc Err() error {\n\treturn errors.New(\"boom\")\n}\n",
	}
	RepairGoArtifacts(arts)
	got := arts["server/handler.go"]
	if strings.Contains(got, "\"net/http\"") || strings.Contains(got, "\"sync\"") {
		t.Fatalf("expected unused imports to be removed, got:\n%s", got)
	}
	if !strings.Contains(got, "\"errors\"") {
		t.Fatalf("expected missing errors import to be added, got:\n%s", got)
	}
	if defects := CheckGoArtifacts(arts, "kvservice"); len(defects) != 0 {
		t.Fatalf("expected repaired Go file to pass CheckGoArtifacts, got %v", defects)
	}
}

