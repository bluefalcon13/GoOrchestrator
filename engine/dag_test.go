package engine

import (
	"context"
	"strings"
	"testing"

	"go-orchestrator/llm"
	"go-orchestrator/tasks"
)

type dummyHandler struct{}

func (d *dummyHandler) Execute(ctx context.Context, input tasks.TaskInput) (tasks.TaskOutput, error) {
	return tasks.TaskOutput{Content: "dummy"}, nil
}
func (d *dummyHandler) Description() string { return "dummy" }

func TestValidatePlanSpec_ValidDAG(t *testing.T) {
	reg := tasks.NewRegistry()
	reg.Register("code_gen", &dummyHandler{})
	reg.Register("text_extract", &dummyHandler{})

	spec := llm.PlanSpec{
		Title: "Test Plan",
		Epics: []llm.EpicSpec{
			{
				ID: "E1", Title: "Epic 1",
				Stories: []llm.StorySpec{
					{
						ID: "E1.S1", Title: "Story 1",
						Tasks: []llm.TaskSpec{
							{ID: "T1", Title: "Task 1", TaskType: "text_extract"},
							{ID: "T2", Title: "Task 2", TaskType: "code_gen", DependsOn: []string{"T1"}},
							{ID: "T3", Title: "Task 3", TaskType: "code_gen", DependsOn: []string{"T1"}},
							{ID: "T4", Title: "Task 4", TaskType: "code_gen", DependsOn: []string{"T2", "T3"}},
						},
					},
				},
			},
		},
	}

	sorted, err := ValidatePlanSpec(spec, reg)
	if err != nil {
		t.Fatalf("unexpected validation error: %v", err)
	}

	if len(sorted) != 4 {
		t.Fatalf("expected 4 sorted tasks, got %d", len(sorted))
	}
	if sorted[0] != "T1" {
		t.Errorf("expected T1 first, got %s", sorted[0])
	}
	if sorted[3] != "T4" {
		t.Errorf("expected T4 last, got %s", sorted[3])
	}
}

func TestValidatePlanSpec_CycleDetection(t *testing.T) {
	reg := tasks.NewRegistry()
	reg.Register("code_gen", &dummyHandler{})

	spec := llm.PlanSpec{
		Title: "Cyclic Plan",
		Epics: []llm.EpicSpec{
			{
				ID: "E1", Title: "Epic 1",
				Stories: []llm.StorySpec{
					{
						ID: "E1.S1", Title: "Story 1",
						Tasks: []llm.TaskSpec{
							{ID: "T1", Title: "Task 1", TaskType: "code_gen", DependsOn: []string{"T2"}},
							{ID: "T2", Title: "Task 2", TaskType: "code_gen", DependsOn: []string{"T1"}},
						},
					},
				},
			},
		},
	}

	_, err := ValidatePlanSpec(spec, reg)
	if err == nil {
		t.Fatal("expected cycle error, got nil")
	}
	if !strings.Contains(err.Error(), "cycle detected") {
		t.Errorf("expected cycle detection message, got %v", err)
	}
}

func TestValidatePlanSpec_MissingDependency(t *testing.T) {
	reg := tasks.NewRegistry()
	reg.Register("code_gen", &dummyHandler{})

	spec := llm.PlanSpec{
		Title: "Missing Dep Plan",
		Epics: []llm.EpicSpec{
			{
				ID: "E1", Title: "Epic 1",
				Stories: []llm.StorySpec{
					{
						ID: "E1.S1", Title: "Story 1",
						Tasks: []llm.TaskSpec{
							{ID: "T1", Title: "Task 1", TaskType: "code_gen", DependsOn: []string{"T_NONEXISTENT"}},
						},
					},
				},
			},
		},
	}

	_, err := ValidatePlanSpec(spec, reg)
	if err == nil {
		t.Fatal("expected missing dep error, got nil")
	}
	if !strings.Contains(err.Error(), "non-existent task") {
		t.Errorf("expected non-existent task error, got %v", err)
	}
}

func TestValidatePlanSpec_UnregisteredHandler(t *testing.T) {
	reg := tasks.NewRegistry()

	spec := llm.PlanSpec{
		Title: "Unregistered Handler Plan",
		Epics: []llm.EpicSpec{
			{
				ID: "E1", Title: "Epic 1",
				Stories: []llm.StorySpec{
					{
						ID: "E1.S1", Title: "Story 1",
						Tasks: []llm.TaskSpec{
							{ID: "T1", Title: "Task 1", TaskType: "unknown_task_type"},
						},
					},
				},
			},
		},
	}

	_, err := ValidatePlanSpec(spec, reg)
	if err == nil {
		t.Fatal("expected unregistered handler error, got nil")
	}
	if !strings.Contains(err.Error(), "unregistered task_type") {
		t.Errorf("expected unregistered task_type error, got %v", err)
	}
}

func TestCheckPlanAtomicity_SmallGoClean(t *testing.T) {
	spec := llm.PlanSpec{
		Title: "ClampInt Helper",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "Clamp",
			Stories: []llm.StorySpec{{
				ID: "E1.S1", Title: "Helper",
				Tasks: []llm.TaskSpec{{
					ID:             "T1",
					Title:          "Implement ClampInt and unit tests",
					Description:    "Implement ClampInt(v, min, max int) int in clamp.go and unit tests in clamp_test.go.",
					TaskType:       "code_gen",
					TargetFiles:    []string{"clamp.go", "clamp_test.go"},
					EstimatedLines: 60,
				}},
			}},
		}},
	}
	if violations := CheckPlanAtomicity(spec); len(violations) != 0 {
		t.Fatalf("expected 0 violations for small-go plan, got %v", violations)
	}
}

func TestCheckPlanAtomicity_MonolithTrapDetected(t *testing.T) {
	spec := llm.PlanSpec{
		Title: "Distributed Rate Limiter",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "Rate Limiter",
			Stories: []llm.StorySpec{{
				ID: "E1.S1", Title: "All-in-one",
				Tasks: []llm.TaskSpec{{
					ID:          "T1",
					Title:       "Build distributed rate-limiter HTTP middleware",
					Description: "Implement HTTP middleware with Redis storage backend, Prometheus metrics, config loader, and full integration test suite.",
					TaskType:    "code_gen",
				}},
			}},
		}},
	}
	violations := CheckPlanAtomicity(spec)
	if len(violations) != 1 {
		t.Fatalf("expected 1 violation for monolith-trap task, got %d (%v)", len(violations), violations)
	}
	err := FormatAtomicityError(violations)
	if err == nil || !strings.Contains(err.Error(), "distinct architectural concerns") {
		t.Fatalf("expected distinct architectural concerns error, got %v", err)
	}
}

func TestCheckPlanAtomicity_TooManyTargetFiles(t *testing.T) {
	spec := llm.PlanSpec{
		Title: "Multi-file task",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "E1",
			Stories: []llm.StorySpec{{
				ID: "E1.S1", Title: "S1",
				Tasks: []llm.TaskSpec{{
					ID:          "T1",
					Title:       "Touch 3 files",
					Description: "Update a.go, b.go, and c.go.",
					TaskType:    "code_gen",
					TargetFiles: []string{"a.go", "b.go", "c.go"},
				}},
			}},
		}},
	}
	violations := CheckPlanAtomicity(spec)
	if len(violations) != 1 || !strings.Contains(violations[0].String(), "affects 3 files") {
		t.Fatalf("expected 3 files violation, got %v", violations)
	}
}

func TestCheckPlanAtomicity_EstimatedLinesExceeded(t *testing.T) {
	spec := llm.PlanSpec{
		Title: "Big file task",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "E1",
			Stories: []llm.StorySpec{{
				ID: "E1.S1", Title: "S1",
				Tasks: []llm.TaskSpec{{
					ID:             "T1",
					Title:          "Large implementation",
					Description:    "Implement large engine in engine.go.",
					TaskType:       "code_gen",
					EstimatedLines: 400,
				}},
			}},
		}},
	}
	violations := CheckPlanAtomicity(spec)
	if len(violations) != 1 || !strings.Contains(violations[0].String(), "estimated_lines is 400") {
		t.Fatalf("expected estimated_lines violation, got %v", violations)
	}
}

func TestCheckPlanAtomicity_DecomposedRateLimiterClean(t *testing.T) {
	spec := llm.PlanSpec{
		Title: "Decomposed Distributed Rate Limiter",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "Rate Limiter",
			Stories: []llm.StorySpec{{
				ID: "E1.S1", Title: "Atomic Modules",
				Tasks: []llm.TaskSpec{
					{ID: "T1", Title: "Config struct", Description: "Define RateLimiterConfig in config.go.", TaskType: "code_gen", TargetFiles: []string{"config.go"}, EstimatedLines: 60},
					{ID: "T2", Title: "Redis store", Description: "Implement Redis token bucket store in redis_store.go.", TaskType: "code_gen", DependsOn: []string{"T1"}, TargetFiles: []string{"redis_store.go"}, EstimatedLines: 110},
					{ID: "T3", Title: "Prometheus metrics", Description: "Add rate limiter Prometheus counters in metrics.go.", TaskType: "code_gen", TargetFiles: []string{"metrics.go"}, EstimatedLines: 50},
					{ID: "T4", Title: "HTTP middleware", Description: "Implement HTTP middleware in middleware.go.", TaskType: "code_gen", DependsOn: []string{"T1", "T2", "T3"}, TargetFiles: []string{"middleware.go"}, EstimatedLines: 90},
					{ID: "T5", Title: "Integration tests", Description: "Add integration test suite in middleware_test.go.", TaskType: "code_gen", DependsOn: []string{"T4"}, TargetFiles: []string{"middleware_test.go"}, EstimatedLines: 120},
				},
			}},
		}},
	}
	if violations := CheckPlanAtomicity(spec); len(violations) != 0 {
		t.Fatalf("expected 0 violations for properly decomposed plan, got %v", violations)
	}
}

func TestCheckPlanAtomicity_UnderspecifiedTaskRejected(t *testing.T) {
	spec := llm.PlanSpec{
		Title: "Underspecified",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "E1",
			Stories: []llm.StorySpec{{
				ID: "S1", Title: "S1",
				Tasks: []llm.TaskSpec{{
					ID:                 "T5",
					TaskType:           "code_gen",
					AcceptanceCriteria: []string{"Prometheus counters exist"},
				}},
			}},
		}},
	}
	violations := CheckPlanAtomicity(spec)
	if len(violations) != 1 || !strings.Contains(violations[0].String(), "underspecified task") {
		t.Fatalf("expected underspecified task violation, got %v", violations)
	}
}

func TestCheckPlanAtomicity_DedicatedIntegrationTestAllowed(t *testing.T) {
	spec := llm.PlanSpec{
		Title: "Rate Limiter Integration Test",
		Epics: []llm.EpicSpec{{
			ID: "E1", Title: "Validation",
			Stories: []llm.StorySpec{{
				ID: "S1", Title: "Integration",
				Tasks: []llm.TaskSpec{{
					ID:             "TASK_007",
					Title:          "Integration Testing",
					Description:    "Write integration tests to verify the HTTP middleware and Redis backend interaction.",
					TaskType:       "code_gen",
					TargetFiles:    []string{"tests/integration_test.go"},
					EstimatedLines: 100,
				}},
			}},
		}},
	}
	if violations := CheckPlanAtomicity(spec); len(violations) != 0 {
		t.Fatalf("expected dedicated 1-file integration test task to pass atomicity check, got %v", violations)
	}
}

func TestValidatePlanSpec_RejectsEmptyStoryAllowsDeferredEpic(t *testing.T) {
	reg := tasks.NewRegistry()
	reg.Register("code_gen", tasks.NewCodeGenHandler(llm.NewMockClient("m", 0)))

	// Story with 0 tasks must fail
	emptyStory := llm.PlanSpec{
		Title: "Bad Plan",
		Epics: []llm.EpicSpec{
			{ID: "E1", Stories: []llm.StorySpec{{ID: "S1", Tasks: []llm.TaskSpec{{ID: "T1", TaskType: "code_gen"}}}}},
			{ID: "E2", Stories: []llm.StorySpec{{ID: "S2", Tasks: nil}}},
		},
	}
	if _, err := ValidatePlanSpec(emptyStory, reg); err == nil || !strings.Contains(err.Error(), "contains no tasks") {
		t.Fatalf("expected empty story rejection, got: %v", err)
	}

	// Deferred Epic with 0 stories must pass
	deferredEpic := llm.PlanSpec{
		Title: "Staggered Plan",
		Epics: []llm.EpicSpec{
			{ID: "E1", Stories: []llm.StorySpec{{ID: "S1", Tasks: []llm.TaskSpec{{ID: "T1", TaskType: "code_gen"}}}}},
			{ID: "E2"},
		},
	}
	if _, err := ValidatePlanSpec(deferredEpic, reg); err != nil {
		t.Fatalf("expected deferred epic with 0 stories to pass, got: %v", err)
	}
}

