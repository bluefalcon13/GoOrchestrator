package engine

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"go-orchestrator/llm"
	"go-orchestrator/tasks"
)

func setupTestEngine(t *testing.T) (*Orchestrator, chan any, context.CancelFunc) {
	// Mock client with zero latency for fast deterministic unit tests
	mock := llm.NewMockClient("mock-test", 0)
	lrm := llm.NewLRMPersonaEngine(mock)

	registry := tasks.NewRegistry()
	registry.Register("code_gen", tasks.NewCodeGenHandler(mock))
	registry.Register("text_extract", tasks.NewTextExtractHandler(mock))

	eventCh := make(chan any, 100)
	orch := NewOrchestrator(lrm, mock, registry, eventCh)

	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		_ = orch.RunEventLoop(ctx, nil)
	}()

	return orch, eventCh, cancel
}

func pollPlan(t *testing.T, eventCh chan any, planID string, timeout time.Duration, condition func(*PlanNode) bool) *PlanNode {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		replyCh := make(chan GetPlanResult, 1)
		eventCh <- GetPlanQuery{PlanID: planID, ReplyCh: replyCh}
		res := <-replyCh
		if res.Found && condition(res.Plan) {
			return res.Plan
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for plan condition on %s", planID)
	return nil
}

func TestOrchestrator_EndToEndSuccess(t *testing.T) {
	_, eventCh, cancel := setupTestEngine(t)
	defer cancel()

	planSpec := llm.PlanSpec{
		ID:        "plan-e2e",
		Title:     "Build Rate Limiter",
		Objective: "Implement in-memory rate limiter",
		Epics: []llm.EpicSpec{
			{
				ID: "E1", Title: "Core Engineering",
				Stories: []llm.StorySpec{
					{
						ID: "E1.S1", Title: "Rate Limiter Core",
						Tasks: []llm.TaskSpec{
							{
								ID:          "T1",
								Title:       "Define rate limiter types",
								Description: "Define Limiter struct and options in Go",
								TaskType:    "code_gen",
								Params:      json.RawMessage(`{"language":"go","package":"limiter","filename":"limiter.go"}`),
							},
							{
								ID:          "T2",
								Title:       "Extract rate limiter requirements",
								Description: "Extract constraints from docs",
								TaskType:    "text_extract",
								DependsOn:   []string{"T1"},
								Params:      json.RawMessage(`{"fields":["goals","constraints"]}`),
							},
						},
					},
				},
			},
		},
	}

	planBytes, _ := json.Marshal(planSpec)
	replyCh := make(chan CommandResult, 1)
	eventCh <- SeedPlanEvent{PlanID: planSpec.ID, RawJSON: string(planBytes), ReplyCh: replyCh}
	res := <-replyCh
	if !res.Success {
		t.Fatalf("failed to seed plan: %v", res.Err)
	}

	finalPlan := pollPlan(t, eventCh, planSpec.ID, 3*time.Second, func(p *PlanNode) bool {
		return p.Status == PlanStatusCompleted
	})

	if finalPlan.Status != PlanStatusCompleted {
		t.Errorf("expected plan status Completed, got %s", finalPlan.Status)
	}
	if finalPlan.Epics[0].Status != PlanStatusCompleted {
		t.Errorf("expected epic status Completed, got %s", finalPlan.Epics[0].Status)
	}
	if finalPlan.Epics[0].Stories[0].Status != PlanStatusCompleted {
		t.Errorf("expected story status Completed, got %s", finalPlan.Epics[0].Stories[0].Status)
	}
}

func TestOrchestrator_TacticalRetry(t *testing.T) {
	_, eventCh, cancel := setupTestEngine(t)
	defer cancel()

	// "flaky" triggers defective first output in mock, which is rejected by reviewer,
	// feedback is appended, and second attempt succeeds.
	planSpec := llm.PlanSpec{
		ID:        "plan-flaky",
		Title:     "Flaky Task Test",
		Objective: "Test retry mechanism",
		Epics: []llm.EpicSpec{
			{
				ID: "E1", Title: "Epic",
				Stories: []llm.StorySpec{
					{
						ID: "E1.S1", Title: "Story",
						Tasks: []llm.TaskSpec{
							{
								ID:          "T1",
								Title:       "Build flaky component",
								Description: "This is a flaky implementation requiring retry",
								TaskType:    "code_gen",
								Params:      json.RawMessage(`{"language":"go","package":"core"}`),
							},
						},
					},
				},
			},
		},
	}

	planBytes, _ := json.Marshal(planSpec)
	replyCh := make(chan CommandResult, 1)
	eventCh <- SeedPlanEvent{PlanID: planSpec.ID, RawJSON: string(planBytes), ReplyCh: replyCh}
	res := <-replyCh
	if !res.Success {
		t.Fatalf("failed to seed plan: %v", res.Err)
	}

	finalPlan := pollPlan(t, eventCh, planSpec.ID, 3*time.Second, func(p *PlanNode) bool {
		return p.Status == PlanStatusCompleted
	})

	task := finalPlan.Epics[0].Stories[0].Tasks[0]
	if task.Attempts < 2 {
		t.Errorf("expected task to have at least 2 attempts due to retry, got %d", task.Attempts)
	}
	if len(task.FeedbackHistory) == 0 {
		t.Errorf("expected task to record feedback history on retry")
	}
}

func TestOrchestrator_StrategicEscalation_Split(t *testing.T) {
	_, eventCh, cancel := setupTestEngine(t)
	defer cancel()

	// "monolithic" triggers repeated review failures; max retries exceeded triggers
	// Project Manager triage which selects ActionSplit. Subtasks are spliced and executed.
	planSpec := llm.PlanSpec{
		ID:        "plan-split",
		Title:     "Monolithic Task Test",
		Objective: "Test PM decomposition",
		Epics: []llm.EpicSpec{
			{
				ID: "E1", Title: "Epic",
				Stories: []llm.StorySpec{
					{
						ID: "E1.S1", Title: "Story",
						Tasks: []llm.TaskSpec{
							{
								ID:          "T1",
								Title:       "Monolithic task",
								Description: "This is a monolithic system that needs splitting",
								TaskType:    "code_gen",
								Params:      json.RawMessage(`{"language":"go","package":"monolith"}`),
							},
						},
					},
				},
			},
		},
	}

	planBytes, _ := json.Marshal(planSpec)
	replyCh := make(chan CommandResult, 1)
	eventCh <- SeedPlanEvent{PlanID: planSpec.ID, RawJSON: string(planBytes), ReplyCh: replyCh}
	res := <-replyCh
	if !res.Success {
		t.Fatalf("failed to seed plan: %v", res.Err)
	}

	finalPlan := pollPlan(t, eventCh, planSpec.ID, 5*time.Second, func(p *PlanNode) bool {
		return p.Status == PlanStatusCompleted
	})

	story := finalPlan.Epics[0].Stories[0]
	if len(story.Tasks) <= 1 {
		t.Errorf("expected subtasks to be spliced into story, found %d tasks", len(story.Tasks))
	}
}

func TestOrchestrator_StrategicEscalation_ClarificationAndResume(t *testing.T) {
	_, eventCh, cancel := setupTestEngine(t)
	defer cancel()

	// "ambiguous" triggers Reviewer NeedsClarification -> Project Manager ActionClarify.
	// Task pauses in AwaitingClarification, dependent task T2 is Blocked.
	// We submit clarification via ClarificationResolvedEvent -> T1 resumes and completes,
	// T2 unblocks and completes.
	planSpec := llm.PlanSpec{
		ID:        "plan-clarify",
		Title:     "Ambiguous Task Test",
		Objective: "Test clarification flow",
		Epics: []llm.EpicSpec{
			{
				ID: "E1", Title: "Epic",
				Stories: []llm.StorySpec{
					{
						ID: "E1.S1", Title: "Story",
						Tasks: []llm.TaskSpec{
							{
								ID:          "T1",
								Title:       "Ambiguous task",
								Description: "This description is ambiguous and lacks specs",
								TaskType:    "code_gen",
								Params:      json.RawMessage(`{"language":"go","package":"ambig"}`),
							},
							{
								ID:          "T2",
								Title:       "Dependent task",
								Description: "Depends on T1",
								TaskType:    "text_extract",
								DependsOn:   []string{"T1"},
							},
						},
					},
				},
			},
		},
	}

	planBytes, _ := json.Marshal(planSpec)
	replyCh := make(chan CommandResult, 1)
	eventCh <- SeedPlanEvent{PlanID: planSpec.ID, RawJSON: string(planBytes), ReplyCh: replyCh}
	res := <-replyCh
	if !res.Success {
		t.Fatalf("failed to seed plan: %v", res.Err)
	}

	// 1. Wait for T1 to pause in AwaitingClarification
	pausedPlan := pollPlan(t, eventCh, planSpec.ID, 3*time.Second, func(p *PlanNode) bool {
		t1 := p.Epics[0].Stories[0].Tasks[0]
		return t1.Status == StatusAwaitingClarification
	})

	t1 := pausedPlan.Epics[0].Stories[0].Tasks[0]
	t2 := pausedPlan.Epics[0].Stories[0].Tasks[1]
	if t1.Status != StatusAwaitingClarification {
		t.Fatalf("expected T1 to be AwaitingClarification, got %s", t1.Status)
	}
	if t2.Status != StatusBlocked {
		t.Fatalf("expected T2 to be Blocked, got %s", t2.Status)
	}
	if t1.PendingQuestion == "" {
		t.Fatalf("expected T1 to have a pending clarifying question")
	}

	// 2. Submit clarification
	clarifyReply := make(chan CommandResult, 1)
	eventCh <- ClarificationResolvedEvent{
		PlanID: planSpec.ID,
		TaskID: "T1",
		Interpretation: llm.ClarificationInterpretation{
			AmendedDescription: "Implement a thread-safe token bucket limiter using sync.Mutex.",
			Acknowledgement:    "Clarification accepted.",
		},
		Answer:  "Use sync.Mutex and replenish tokens every second.",
		ReplyCh: clarifyReply,
	}

	cRes := <-clarifyReply
	if !cRes.Success {
		t.Fatalf("failed to resolve clarification: %v", cRes.Message)
	}

	// 3. Verify entire plan runs to Completed
	resumedPlan := pollPlan(t, eventCh, planSpec.ID, 4*time.Second, func(p *PlanNode) bool {
		return p.Status == PlanStatusCompleted
	})

	if resumedPlan.Status != PlanStatusCompleted {
		t.Errorf("expected plan to reach Completed after clarification, got %s", resumedPlan.Status)
	}
}

func TestOrchestrator_DiamondFanInDAG(t *testing.T) {
	_, eventCh, cancel := setupTestEngine(t)
	defer cancel()

	planSpec := llm.PlanSpec{
		ID:        "plan-diamond-fanin",
		Title:     "Diamond Fan-In DAG",
		Objective: "Verify JoinNode fan-in convergence",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "Core",
			Stories: []llm.StorySpec{{
				ID: "E1.S1", Title: "Diamond",
				Tasks: []llm.TaskSpec{
					{ID: "T1", Title: "Root", Description: "Root task", TaskType: "code_gen"},
					{ID: "T2", Title: "Left", Description: "Left branch", TaskType: "code_gen", DependsOn: []string{"T1"}},
					{ID: "T3", Title: "Right", Description: "Right branch", TaskType: "code_gen", DependsOn: []string{"T1"}},
					{ID: "T4", Title: "Join", Description: "Converge branches", TaskType: "code_gen", DependsOn: []string{"T2", "T3"}},
				},
			}},
		}},
	}

	planBytes, _ := json.Marshal(planSpec)
	replyCh := make(chan CommandResult, 1)
	eventCh <- SeedPlanEvent{PlanID: planSpec.ID, RawJSON: string(planBytes), ReplyCh: replyCh}
	res := <-replyCh
	if !res.Success {
		t.Fatalf("failed to seed diamond plan: %v", res.Err)
	}

	finalPlan := pollPlan(t, eventCh, planSpec.ID, 4*time.Second, func(p *PlanNode) bool {
		return p.Status == PlanStatusCompleted || p.Status == PlanStatusFailed
	})
	if finalPlan.Status != PlanStatusCompleted {
		t.Fatalf("expected diamond plan to reach Completed, got %s", finalPlan.Status)
	}
	for _, task := range finalPlan.Epics[0].Stories[0].Tasks {
		if task.Status != StatusCompleted {
			t.Errorf("expected task %s Completed, got %s", task.ID, task.Status)
		}
	}
}

func TestOrchestrator_LookaheadPipeliningAndReviewerPriority(t *testing.T) {
	orch, eventCh, cancel := setupTestEngine(t)
	defer cancel()

	// 1. Verify Reviewer Priority Gate: waitForIdleReviewLane blocks while enterReview is active.
	orch.enterReview()
	waitDone := make(chan error, 1)
	go func() {
		waitDone <- orch.waitForIdleReviewLane(context.Background())
	}()
	select {
	case err := <-waitDone:
		t.Fatalf("expected waitForIdleReviewLane to block while review is active, returned early: %v", err)
	case <-time.After(30 * time.Millisecond):
	}
	orch.leaveReview()
	select {
	case err := <-waitDone:
		if err != nil {
			t.Fatalf("waitForIdleReviewLane returned error after leaveReview: %v", err)
		}
	case <-time.After(1 * time.Second):
		t.Fatalf("waitForIdleReviewLane did not unblock after leaveReview")
	}

	// 2. Verify 2-epic plan with deferred Epic 2 completes end-to-end via Lookahead + 0ms export-diff skip.
	planSpec := llm.PlanSpec{
		ID:        "plan-lookahead-1",
		Title:     "Lookahead Pipelining",
		Objective: "Verify 1-Epic Lookahead pre-decomposition and splicing",
		Contract:  llm.ProjectContract{ModulePath: "ratelimiter"},
		Epics: []llm.EpicSpec{
			{
				ID: "E1", Title: "Core",
				Stories: []llm.StorySpec{{
					ID: "E1.S1", Title: "Core Types",
					Tasks: []llm.TaskSpec{{
						ID:             "T1",
						Title:          "Define core types",
						Description:    "Define RateLimiter interface in core.go",
						TaskType:       "code_gen",
						TargetFiles:    []string{"core.go"},
						EstimatedLines: 40,
					}},
				}},
			},
			{
				ID:          "E2",
				Title:       "Middleware",
				Description: "HTTP middleware building on E1",
			},
		},
	}

	planBytes, _ := json.Marshal(planSpec)
	replyCh := make(chan CommandResult, 1)
	eventCh <- SeedPlanEvent{PlanID: planSpec.ID, RawJSON: string(planBytes), ReplyCh: replyCh}
	res := <-replyCh
	if !res.Success {
		t.Fatalf("failed to seed lookahead plan: %v", res.Err)
	}

	finalPlan := pollPlan(t, eventCh, planSpec.ID, 5*time.Second, func(p *PlanNode) bool {
		return p.Status == PlanStatusCompleted || p.Status == PlanStatusFailed
	})
	if finalPlan.Status != PlanStatusCompleted {
		t.Fatalf("expected lookahead plan to reach Completed, got %s", finalPlan.Status)
	}
	if len(finalPlan.Epics[1].Stories) == 0 || len(finalPlan.Epics[1].Stories[0].Tasks) == 0 {
		t.Fatalf("expected deferred Epic E2 to be decomposed and spliced by lookahead")
	}
	if finalPlan.Epics[1].Stories[0].Tasks[0].Status != StatusCompleted {
		t.Fatalf("expected E2 task Completed, got %s", finalPlan.Epics[1].Stories[0].Tasks[0].Status)
	}
}

type countingCodeGenHandler struct {
	called *bool
}

func (h *countingCodeGenHandler) Description() string { return "counting mock" }

func (h *countingCodeGenHandler) Execute(ctx context.Context, input tasks.TaskInput) (tasks.TaskOutput, error) {
	*h.called = true
	return tasks.TaskOutput{Content: "should not run"}, nil
}

func TestExecuteTaskNode_JoinNodeCompletesWithoutRedispatch(t *testing.T) {
	mock := llm.NewMockClient("mock-test", 0)
	lrm := llm.NewLRMPersonaEngine(mock)
	reg := tasks.NewRegistry()
	handlerCalled := false
	reg.Register("code_gen", &countingCodeGenHandler{called: &handlerCalled})

	eventCh := make(chan any, 32)
	orch := NewOrchestrator(lrm, mock, reg, eventCh)
	plan := &PlanNode{
		ID:     "plan-join-test",
		Title:  "Join Test",
		Status: PlanStatusRunning,
		Epics: []*EpicNode{{
			ID:     "E1",
			Status: PlanStatusRunning,
			Stories: []*StoryNode{{
				ID:     "S1",
				Status: PlanStatusRunning,
				Tasks: []*TaskNode{
					{
						ID:        "T1.s1",
						TaskType:  "code_gen",
						Status:    StatusCompleted,
						Output:    "sub1",
						Artifacts: map[string]string{"a.go": "package a\n"},
					},
					{
						ID:         "T1",
						TaskType:   "code_gen",
						Status:     StatusPending,
						IsJoinNode: true,
						SubTaskIDs: []string{"T1.s1"},
						DependsOn:  []string{"T1.s1"},
						Artifacts:  map[string]string{"stale.go": "package bad\n"},
					},
				},
			}},
		}},
	}
	orch.mu.Lock()
	orch.plans[plan.ID] = plan
	orch.mu.Unlock()

	out, err := orch.executeTaskNode(nil, plan.ID, "T1")
	if err != nil {
		t.Fatalf("executeTaskNode join failed: %v", err)
	}
	if handlerCalled {
		t.Fatalf("expected join node not to dispatch handler")
	}
	if !strings.Contains(out, "sub1") {
		t.Fatalf("expected join output to include sub-task output, got %q", out)
	}
	t1 := orch.findTaskLocked(plan, "T1")
	if t1.Status != StatusCompleted || t1.Artifacts["a.go"] != "package a\n" {
		t.Fatalf("expected T1 Completed with merged artifact, got status=%s artifacts=%v", t1.Status, t1.Artifacts)
	}
	if _, hasStale := t1.Artifacts["stale.go"]; hasStale {
		t.Fatalf("expected stale pre-split artifact to be cleared on join completion, got %v", t1.Artifacts)
	}
}

func TestApplyClarification_IgnoresCompletedTask(t *testing.T) {
	orch, _, cancel := setupTestEngine(t)
	defer cancel()

	plan := &PlanNode{
		ID:     "plan-clarify-done",
		Title:  "Clarify Completed Test",
		Status: PlanStatusRunning,
		Epics: []*EpicNode{{
			ID:     "E1",
			Status: PlanStatusRunning,
			Stories: []*StoryNode{{
				ID:     "S1",
				Status: PlanStatusRunning,
				Tasks: []*TaskNode{{
					ID:       "T1",
					TaskType: "code_gen",
					Status:   StatusCompleted,
					Output:   "done",
				}},
			}},
		}},
	}
	orch.mu.Lock()
	orch.plans[plan.ID] = plan
	orch.mu.Unlock()

	replyCh := make(chan CommandResult, 1)
	orch.handleClarificationResolved(context.Background(), ClarificationResolvedEvent{
		PlanID:  plan.ID,
		TaskID:  "T1",
		Answer:  "stale clarification",
		ReplyCh: replyCh,
	})
	res := <-replyCh
	if !res.Success || !strings.Contains(res.Message, "No-op") {
		t.Fatalf("expected no-op clarification result, got success=%v msg=%q", res.Success, res.Message)
	}
	if orch.findTaskLocked(plan, "T1").Status != StatusCompleted {
		t.Fatalf("expected T1 to remain Completed")
	}
}

func TestApplyClarification_RedirectsJoinNodeToFailedSubTask(t *testing.T) {
	orch, _, cancel := setupTestEngine(t)
	defer cancel()

	plan := &PlanNode{
		ID:     "plan-clarify-join",
		Title:  "Clarify Join Node Test",
		Status: PlanStatusFailed,
		Epics: []*EpicNode{{
			ID:     "E1",
			Status: PlanStatusFailed,
			Stories: []*StoryNode{{
				ID:     "S1",
				Status: PlanStatusFailed,
				Tasks: []*TaskNode{
					{
						ID:       "T1.s1",
						TaskType: "code_gen",
						Status:   StatusCompleted,
					},
					{
						ID:        "T1.s2",
						TaskType:  "code_gen",
						Status:    StatusFailed,
						DependsOn: []string{"T1.s1"},
					},
					{
						ID:         "T1",
						TaskType:   "code_gen",
						Status:     StatusBlocked,
						IsJoinNode: true,
						SubTaskIDs: []string{"T1.s1", "T1.s2"},
						DependsOn:  []string{"T1.s2"},
					},
				},
			}},
		}},
	}
	orch.mu.Lock()
	orch.plans[plan.ID] = plan
	orch.mu.Unlock()

	replyCh := make(chan CommandResult, 1)
	orch.handleClarificationResolved(context.Background(), ClarificationResolvedEvent{
		PlanID:  plan.ID,
		TaskID:  "T1",
		Answer:  "fix sub-task",
		ReplyCh: replyCh,
	})
	res := <-replyCh
	if !res.Success {
		t.Fatalf("expected redirected clarification to succeed, got %q", res.Message)
	}
	orch.mu.RLock()
	t1s2Status := orch.findTaskLocked(plan, "T1.s2").Status
	t1Status := orch.findTaskLocked(plan, "T1").Status
	orch.mu.RUnlock()
	if t1s2Status != StatusPending {
		t.Fatalf("expected T1.s2 to be reset to Pending, got %s", t1s2Status)
	}
	if t1Status != StatusPending {
		t.Fatalf("expected T1 to be unblocked to Pending, got %s", t1Status)
	}
}

func TestResetInterruptedTasksLocked_UnsticksZombieRunningPlan(t *testing.T) {
	orch, _, cancel := setupTestEngine(t)
	defer cancel()

	plan := &PlanNode{
		ID:     "plan-zombie-reset",
		Title:  "Zombie Reset Test",
		Status: PlanStatusRunning,
		Epics: []*EpicNode{{
			ID:     "E1",
			Status: PlanStatusRunning,
			Stories: []*StoryNode{{
				ID:     "S1",
				Status: PlanStatusRunning,
				Tasks: []*TaskNode{
					{ID: "T1", TaskType: "code_gen", Status: StatusFailed},
					{ID: "T2", TaskType: "code_gen", Status: StatusRunning},
					{ID: "T3", TaskType: "code_gen", Status: StatusReviewing},
				},
			}},
		}},
	}

	orch.mu.Lock()
	orch.resetInterruptedTasksLocked(plan)
	orch.mu.Unlock()

	if orch.findTaskLocked(plan, "T2").Status != StatusPending {
		t.Fatalf("expected interrupted T2 to reset to Pending, got %s", orch.findTaskLocked(plan, "T2").Status)
	}
	if orch.findTaskLocked(plan, "T3").Status != StatusPending {
		t.Fatalf("expected interrupted T3 to reset to Pending, got %s", orch.findTaskLocked(plan, "T3").Status)
	}
	if plan.Status != PlanStatusFailed {
		t.Fatalf("expected plan to roll up to Failed once interrupted tasks reset, got %s", plan.Status)
	}
}


