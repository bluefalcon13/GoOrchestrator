package engine

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"go-orchestrator/llm"
)

func TestWorkerRouter_RegistrationAndList(t *testing.T) {
	router := NewWorkerRouter(llm.ModeMock)

	npu := WorkerNode{
		ID:          "npu-local",
		Name:        "AMD XDNA 2 NPU",
		URL:         "http://localhost:8001",
		Type:        "npu",
		MaxContext:  8192,
		Concurrency: 1,
		Tags:        []string{"npu", "local"},
	}

	gpu := WorkerNode{
		ID:          "desktop-9070xt",
		Name:        "Radeon RX 9070XT Worker",
		URL:         "http://192.168.50.100:8000",
		Type:        "gpu",
		MaxContext:  32768,
		Concurrency: 4,
		Tags:        []string{"gpu", "remote", "high-context"},
	}

	if err := router.RegisterWorker(npu); err != nil {
		t.Fatalf("failed to register npu: %v", err)
	}
	if err := router.RegisterWorker(gpu); err != nil {
		t.Fatalf("failed to register gpu: %v", err)
	}

	workers := router.ListWorkers()
	if len(workers) != 2 {
		t.Fatalf("expected 2 workers, got %d", len(workers))
	}

	if err := router.Heartbeat("npu-local"); err != nil {
		t.Fatalf("heartbeat failed: %v", err)
	}

	if err := router.UnregisterWorker("desktop-9070xt"); err != nil {
		t.Fatalf("unregister failed: %v", err)
	}

	workers = router.ListWorkers()
	if len(workers) != 1 || workers[0].ID != "npu-local" {
		t.Fatalf("expected 1 remaining worker (npu-local), got %v", workers)
	}
}

func TestWorkerRouter_ContextSizeRouting(t *testing.T) {
	router := NewWorkerRouter(llm.ModeMock)

	_ = router.RegisterWorker(WorkerNode{
		ID:          "npu-local",
		Name:        "AMD NPU",
		URL:         "http://localhost:8001",
		Type:        "npu",
		MaxContext:  8192,
		Concurrency: 1,
		Tags:        []string{"npu", "local"},
	})

	_ = router.RegisterWorker(WorkerNode{
		ID:          "desktop-9070xt",
		Name:        "Radeon 9070XT",
		URL:         "http://192.168.50.100:8000",
		Type:        "gpu",
		MaxContext:  32768,
		Concurrency: 4,
	})

	// 1. Small request (500 tokens): should prefer GPU over NPU
	smallNode, err := router.SelectWorker(500)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if smallNode.ID != "desktop-9070xt" {
		t.Errorf("expected desktop-9070xt for small request, got %s", smallNode.ID)
	}
	router.releaseWorker(smallNode.ID)

	// 2. Small request explicitly requesting "npu" tag: should route to NPU
	npuNode, err := router.SelectWorker(500, "npu")
	if err != nil {
		t.Fatalf("unexpected error selecting npu tag: %v", err)
	}
	if npuNode.ID != "npu-local" {
		t.Errorf("expected npu-local for explicit npu tag, got %s", npuNode.ID)
	}
	router.releaseWorker(npuNode.ID)

	// 3. Large request exceeding 8192 (e.g. 15,000 tokens): routes to 9070XT; explicit npu tag cannot satisfy it
	largeNode, err := router.SelectWorker(15000)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if largeNode.ID != "desktop-9070xt" {
		t.Errorf("expected desktop-9070xt for large request, got %s", largeNode.ID)
	}
	router.releaseWorker(largeNode.ID)

	if _, err = router.SelectWorker(15000, "npu"); err != ErrNoWorkersAvailable {
		t.Errorf("expected ErrNoWorkersAvailable for 15k tokens on npu, got %v", err)
	}

	// 4. Monstrous request exceeding all workers (e.g. 50,000 tokens): should return ErrNoWorkersAvailable
	if _, err = router.SelectWorker(50000); err != ErrNoWorkersAvailable {
		t.Errorf("expected ErrNoWorkersAvailable for 50k tokens, got %v", err)
	}
}

func TestWorkerRouter_CompleteTransparentRouting(t *testing.T) {
	mockClient := llm.NewMockClient("mock-qwen", 0)
	router := NewWorkerRouter(llm.ModeMock)

	node := WorkerNode{
		ID:          "npu-local",
		Name:        "AMD NPU",
		URL:         "http://localhost:8001",
		Type:        "npu",
		MaxContext:  8192,
		Concurrency: 1,
	}
	_ = router.RegisterWorker(node)
	// Inject mock client directly for deterministic unit testing
	router.workers["npu-local"].SetClientForTest(mockClient)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	resp, err := router.Complete(ctx, llm.CompletionRequest{
		Messages: []llm.Message{
			{Role: llm.RoleUser, Content: "Hello worker router"},
		},
	})
	if err != nil {
		t.Fatalf("Complete failed: %v", err)
	}
	if !strings.Contains(resp.Content, "mock") && resp.Content == "" {
		t.Errorf("expected non-empty completion response")
	}

	workers := router.ListWorkers()
	if len(workers) != 1 || workers[0].TotalTokens <= 0 {
		t.Errorf("expected TotalTokens > 0 after completion, got %+v", workers)
	}
}

func TestWorkerRouter_BusyGPUSpillsOverToIdleNPU(t *testing.T) {
	router := NewWorkerRouter(llm.ModeMock)
	_ = router.RegisterWorker(WorkerNode{
		ID:          "gpu-local",
		Type:        "gpu",
		MaxContext:  131072,
		Concurrency: 2,
	})
	_ = router.RegisterWorker(WorkerNode{
		ID:          "npu-local",
		Type:        "npu",
		MaxContext:  8192,
		Concurrency: 1,
	})

	// First two concurrent small requests claim gpu-local (concurrency=2 -> now busy)
	first, err := router.SelectWorker(500)
	if err != nil || first.ID != "gpu-local" {
		t.Fatalf("expected first request on gpu-local, got %v (err=%v)", first, err)
	}
	second, err := router.SelectWorker(500)
	if err != nil || second.ID != "gpu-local" {
		t.Fatalf("expected second request on gpu-local, got %v (err=%v)", second, err)
	}

	// Third concurrent small request should spill over to idle NPU instead of saturating busy GPU
	third, err := router.SelectWorker(500)
	if err != nil || third.ID != "npu-local" {
		t.Fatalf("expected third concurrent request to spill over to npu-local, got %v (err=%v)", third, err)
	}

	router.releaseWorker(first.ID)
	router.releaseWorker(second.ID)
	router.releaseWorker(third.ID)
}

func TestWorkerRouter_ReRegisterPreservesCounters(t *testing.T) {
	router := NewWorkerRouter(llm.ModeMock)
	_ = router.RegisterWorker(WorkerNode{
		ID:          "desktop-9070xt",
		Name:        "Desktop RX 9070 XT",
		URL:         "http://172.30.0.1:8010",
		Type:        "gpu",
		MaxContext:  16384,
		Concurrency: 2,
	})

	sel, err := router.SelectWorker(500)
	if err != nil || sel.ID != "desktop-9070xt" {
		t.Fatalf("expected desktop-9070xt, got %v (err=%v)", sel, err)
	}

	// Simulate 30s heartbeat re-registering the same worker while a job is active
	_ = router.RegisterWorker(WorkerNode{
		ID:          "desktop-9070xt",
		Name:        "Desktop RX 9070 XT",
		URL:         "http://172.30.0.1:8010",
		Type:        "gpu",
		MaxContext:  16384,
		Concurrency: 2,
	})

	workers := router.ListWorkers()
	if len(workers) != 1 {
		t.Fatalf("expected 1 worker, got %d", len(workers))
	}
	if workers[0].ActiveJobs != 1 || workers[0].TotalJobs != 1 {
		t.Fatalf("expected ActiveJobs=1 and TotalJobs=1 preserved, got active=%d total=%d", workers[0].ActiveJobs, workers[0].TotalJobs)
	}
	router.releaseWorker(sel.ID)
}

func TestWorkerRouter_EscalatesToLocalOnAttempt3(t *testing.T) {
	router := NewWorkerRouter(llm.ModeMock, WorkerNode{
		ID:          "gpu-local",
		Name:        "Local 26B",
		Type:        "gpu",
		MaxContext:  131072,
		Concurrency: 3,
		Tags:        []string{"gpu", "local"},
	})
	_ = router.RegisterWorker(WorkerNode{
		ID:          "desktop-9070xt",
		Name:        "Remote 9070XT",
		Type:        "gpu",
		MaxContext:  16384,
		Concurrency: 2,
		Tags:        []string{"gpu", "remote"},
	})

	// Attempt 1 routes to desktop-9070xt (alphabetical tie-breaker)
	if _, err := router.Complete(context.Background(), llm.CompletionRequest{
		Messages: []llm.Message{{Role: llm.RoleUser, Content: "hello"}},
		Metadata: map[string]string{llm.MetaAttempt: "1"},
	}); err != nil {
		t.Fatalf("attempt 1 failed: %v", err)
	}

	// Attempt 3 escalates to gpu-local ("local" tag)
	if _, err := router.Complete(context.Background(), llm.CompletionRequest{
		Messages: []llm.Message{{Role: llm.RoleUser, Content: "hello"}},
		Metadata: map[string]string{llm.MetaAttempt: "3"},
	}); err != nil {
		t.Fatalf("attempt 3 failed: %v", err)
	}

	workers := router.ListWorkers()
	counts := make(map[string]int64)
	for _, w := range workers {
		counts[w.ID] = w.TotalJobs
	}
	if counts["desktop-9070xt"] != 1 || counts["gpu-local"] != 1 {
		t.Fatalf("expected desktop-9070xt=1 and gpu-local=1, got %v", counts)
	}
}

func TestWorkerRouter_RemoteWeightBeatsAlphabeticalLocal(t *testing.T) {
	router := NewWorkerRouter(llm.ModeMock)
	_ = router.RegisterWorker(WorkerNode{
		ID:          "a-gpu-local",
		Name:        "Local 26B",
		Type:        "gpu",
		MaxContext:  131072,
		Concurrency: 3,
		Tags:        []string{"gpu", "local"},
	})
	_ = router.RegisterWorker(WorkerNode{
		ID:          "z-remote-gpu",
		Name:        "Remote 9070XT",
		Type:        "gpu",
		MaxContext:  16384,
		Concurrency: 2,
		Tags:        []string{"gpu", "remote"},
	})

	weights := make(map[string]float64)
	for _, w := range router.ListWorkers() {
		weights[w.ID] = w.Weight
	}
	if weights["a-gpu-local"] != 1.0 || weights["z-remote-gpu"] != 2.0 {
		t.Fatalf("expected default weights a-gpu-local=1.0, z-remote-gpu=2.0, got %v", weights)
	}

	sel1, err := router.SelectWorker(500)
	if err != nil || sel1.ID != "z-remote-gpu" {
		t.Fatalf("expected select #1 on z-remote-gpu, got %v (err=%v)", sel1, err)
	}
	sel2, err := router.SelectWorker(500)
	if err != nil || sel2.ID != "z-remote-gpu" {
		t.Fatalf("expected select #2 on z-remote-gpu, got %v (err=%v)", sel2, err)
	}
	sel3, err := router.SelectWorker(500)
	if err != nil || sel3.ID != "a-gpu-local" {
		t.Fatalf("expected select #3 spillover to a-gpu-local, got %v (err=%v)", sel3, err)
	}

	router.releaseWorker(sel1.ID)
	router.releaseWorker(sel2.ID)
	router.releaseWorker(sel3.ID)

	if _, err := router.Complete(context.Background(), llm.CompletionRequest{
		Messages: []llm.Message{{Role: llm.RoleUser, Content: "hello"}},
		Metadata: map[string]string{llm.MetaAttempt: "3"},
	}); err != nil {
		t.Fatalf("attempt 3 escalation failed: %v", err)
	}

	var localJobs int64
	for _, w := range router.ListWorkers() {
		if w.ID == "a-gpu-local" {
			localJobs = w.TotalJobs
		}
	}
	if localJobs != 2 {
		t.Fatalf("expected a-gpu-local TotalJobs=2 (1 spillover + 1 attempt 3 escalation), got %d", localJobs)
	}
}

type failingLLMClient struct{ err error }

func (f failingLLMClient) Complete(context.Context, llm.CompletionRequest) (llm.CompletionResponse, error) {
	return llm.CompletionResponse{}, f.err
}

func TestWorkerRouter_RemoteUnreachableFailsOverToLocal(t *testing.T) {
	router := NewWorkerRouter(llm.ModeMock)
	_ = router.RegisterWorker(WorkerNode{
		ID:          "desktop-9070xt",
		Name:        "Remote 9070XT",
		Type:        "gpu",
		MaxContext:  16384,
		Concurrency: 2,
		Tags:        []string{"gpu", "remote"},
	})
	router.workers["desktop-9070xt"].SetClientForTest(failingLLMClient{err: errors.New("dial tcp 172.30.0.1:8010: connection refused")})

	_ = router.RegisterWorker(WorkerNode{
		ID:          "gpu-local",
		Name:        "Local 26B",
		Type:        "gpu",
		MaxContext:  131072,
		Concurrency: 3,
		Tags:        []string{"gpu", "local"},
	})
	router.workers["gpu-local"].SetClientForTest(llm.NewMockClient("local-mock", 0))

	resp, err := router.Complete(context.Background(), llm.CompletionRequest{
		Messages: []llm.Message{{Role: llm.RoleUser, Content: "hello"}},
	})
	if err != nil {
		t.Fatalf("expected failover to gpu-local to succeed, got error: %v", err)
	}
	if resp.Model != "local-mock" {
		t.Fatalf("expected failover response from local-mock, got %q", resp.Model)
	}

	var remoteStatus string
	var localJobs int64
	for _, w := range router.ListWorkers() {
		if w.ID == "desktop-9070xt" {
			remoteStatus = w.Status
		}
		if w.ID == "gpu-local" {
			localJobs = w.TotalJobs
		}
	}
	if remoteStatus != "offline" {
		t.Fatalf("expected unreachable remote worker to be marked offline, got %q", remoteStatus)
	}
	if localJobs != 1 {
		t.Fatalf("expected gpu-local TotalJobs=1, got %d", localJobs)
	}
}

