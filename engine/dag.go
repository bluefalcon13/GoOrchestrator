package engine

import (
	"fmt"
	"regexp"
	"sort"
	"strings"

	"go-orchestrator/llm"
	"go-orchestrator/tasks"
)

// ValidatePlanSpec runs Go-side structural validation on a PlanSpec:
// 1. Verifies non-empty and unique task IDs across the entire plan.
// 2. Verifies that every task_type has a registered TaskHandler.
// 3. Verifies that all DependsOn references point to existing task IDs.
// 4. Disallows self-dependencies.
// 5. Performs cycle detection and topological sorting via Kahn's algorithm.
func ValidatePlanSpec(spec llm.PlanSpec, reg *tasks.Registry) ([]string, error) {
	taskMap := make(map[string]llm.TaskSpec)
	for _, epic := range spec.Epics {
		for _, story := range epic.Stories {
			if len(story.Tasks) == 0 {
				return nil, fmt.Errorf("story %q in epic %q contains no tasks", story.ID, epic.ID)
			}
			for _, task := range story.Tasks {
				if strings.TrimSpace(task.ID) == "" {
					return nil, fmt.Errorf("task in story %q has empty ID", story.ID)
				}
				if _, exists := taskMap[task.ID]; exists {
					return nil, fmt.Errorf("duplicate task ID detected: %q", task.ID)
				}
				if reg != nil {
					if _, ok := reg.Get(task.TaskType); !ok {
						return nil, fmt.Errorf("task %q has unregistered task_type %q (registered: %v)",
							task.ID, task.TaskType, reg.List())
					}
				}
				taskMap[task.ID] = task
			}
		}
	}

	if len(taskMap) == 0 {
		return nil, fmt.Errorf("plan %q contains no tasks", spec.Title)
	}

	// Verify dependencies exist and are not self-referential
	for id, task := range taskMap {
		for _, dep := range task.DependsOn {
			if dep == id {
				return nil, fmt.Errorf("task %q cannot depend on itself", id)
			}
			if _, exists := taskMap[dep]; !exists {
				return nil, fmt.Errorf("task %q depends on non-existent task %q", id, dep)
			}
		}
	}

	// Kahn's algorithm for topological sorting and cycle detection
	inDegree := make(map[string]int, len(taskMap))
	adjList := make(map[string][]string, len(taskMap)) // upstream -> list of downstream tasks
	for id := range taskMap {
		inDegree[id] = 0
	}
	for id, task := range taskMap {
		for _, dep := range task.DependsOn {
			inDegree[id]++
			adjList[dep] = append(adjList[dep], id)
		}
	}

	var queue []string
	for id, deg := range inDegree {
		if deg == 0 {
			queue = append(queue, id)
		}
	}
	// Sort queue initially for deterministic ordering
	sort.Strings(queue)

	var sorted []string
	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		sorted = append(sorted, curr)

		for _, downstream := range adjList[curr] {
			inDegree[downstream]--
			if inDegree[downstream] == 0 {
				queue = append(queue, downstream)
			}
		}
		sort.Strings(queue)
	}

	if len(sorted) < len(taskMap) {
		var cyclicNodes []string
		for id, deg := range inDegree {
			if deg > 0 {
				cyclicNodes = append(cyclicNodes, id)
			}
		}
		sort.Strings(cyclicNodes)
		return nil, fmt.Errorf("cycle detected in DAG involving tasks: %s", strings.Join(cyclicNodes, ", "))
	}

	return sorted, nil
}

// BuildAdjacencyLists constructs upstream-to-downstream and downstream-to-upstream mappings for a plan.
func BuildAdjacencyLists(plan *PlanNode) (downstreamMap map[string][]string, upstreamMap map[string][]string) {
	downstreamMap = make(map[string][]string)
	upstreamMap = make(map[string][]string)

	for _, epic := range plan.Epics {
		for _, story := range epic.Stories {
			for _, task := range story.Tasks {
				upstreamMap[task.ID] = append([]string(nil), task.DependsOn...)
				for _, dep := range task.DependsOn {
					downstreamMap[dep] = append(downstreamMap[dep], task.ID)
				}
			}
		}
	}
	return downstreamMap, upstreamMap
}

// FindTransitiveDependents returns all task IDs that transitively depend on rootTaskID.
func FindTransitiveDependents(rootTaskID string, downstreamMap map[string][]string) []string {
	visited := make(map[string]bool)
	var queue []string

	for _, d := range downstreamMap[rootTaskID] {
		queue = append(queue, d)
	}

	for len(queue) > 0 {
		curr := queue[0]
		queue = queue[1:]
		if visited[curr] {
			continue
		}
		visited[curr] = true
		for _, next := range downstreamMap[curr] {
			if !visited[next] {
				queue = append(queue, next)
			}
		}
	}

	result := make([]string, 0, len(visited))
	for id := range visited {
		result = append(result, id)
	}
	sort.Strings(result)
	return result
}

// AtomicityViolation describes why a task violates the 5-Minute MR Rule.
type AtomicityViolation struct {
	TaskID    string
	TaskTitle string
	Reasons   []string
}

func (v AtomicityViolation) String() string {
	return fmt.Sprintf("Task %s (%q): %s", v.TaskID, v.TaskTitle, strings.Join(v.Reasons, "; "))
}

var codeFileRefRegex = regexp.MustCompile(`\b[\w./-]+\.(?:go|py|ts|tsx|js|jsx|rs|java|cpp|c|h|yaml|yml|toml|sql)\b`)

type concernBucket struct {
	name     string
	keywords []string
}

var architecturalConcernBuckets = []concernBucket{
	{name: "storage/backend", keywords: []string{"redis", "postgres", "sqlite", "mysql", "database", "storage backend"}},
	{name: "http/middleware", keywords: []string{"middleware", "http handler", "http server", "router", "endpoint"}},
	{name: "observability", keywords: []string{"metrics", "prometheus", "telemetry", "tracing"}},
	{name: "config", keywords: []string{"config loader", "configuration", "env loader", "config parser"}},
	{name: "integration/e2e tests", keywords: []string{"integration test", "e2e test", "end-to-end test"}},
}

// CheckPlanAtomicity enforces the 5-Minute MR Rule across all tasks in a PlanSpec:
//   - Max 2 affected files (from target_files + file references in title/description)
//   - Max 150 estimated_lines (when specified)
//   - Max 2 distinct architectural concern buckets in a single code_gen task
func CheckPlanAtomicity(spec llm.PlanSpec) []AtomicityViolation {
	var violations []AtomicityViolation

	for _, epic := range spec.Epics {
		for _, story := range epic.Stories {
			for _, task := range story.Tasks {
				var reasons []string

				if strings.TrimSpace(task.Title) == "" && strings.TrimSpace(task.Description) == "" {
					reasons = append(reasons, "missing both title and description (underspecified task)")
				}

				// 1. File count rule (max 2 files)
				fileSet := make(map[string]struct{})
				for _, f := range task.TargetFiles {
					trimmed := strings.TrimSpace(f)
					if trimmed != "" {
						fileSet[trimmed] = struct{}{}
					}
				}
				combinedText := task.Title + " " + task.Description
				for _, match := range codeFileRefRegex.FindAllString(combinedText, -1) {
					fileSet[match] = struct{}{}
				}
				if len(fileSet) > 2 {
					reasons = append(reasons, fmt.Sprintf("affects %d files (max 2 per 5-Minute MR Rule)", len(fileSet)))
				}

				// 2. Line budget rule (max 150 lines)
				if task.EstimatedLines > 150 {
					reasons = append(reasons, fmt.Sprintf("estimated_lines is %d (max 150 per 5-Minute MR Rule)", task.EstimatedLines))
				}

				// 3. Multi-concern monolith rule (for code_gen tasks, excluding dedicated 1-2 file test tasks)
				tt := strings.ToLower(strings.TrimSpace(task.TaskType))
				if (tt == "" || tt == "code_gen" || tt == "code" || tt == "codegen" || tt == "code_generation") && !isDedicatedTestTask(task) {
					lower := strings.ToLower(combinedText)
					var matched []string
					for _, bucket := range architecturalConcernBuckets {
						for _, kw := range bucket.keywords {
							if strings.Contains(lower, kw) {
								matched = append(matched, bucket.name)
								break
							}
						}
					}
					if len(matched) >= 3 {
						reasons = append(reasons, fmt.Sprintf(
							"combines %d distinct architectural concerns (%s); split along interface/dependency seams (1 clear behavioral change per task)",
							len(matched), strings.Join(matched, ", "),
						))
					}
				}

				if len(reasons) > 0 {
					violations = append(violations, AtomicityViolation{
						TaskID:    task.ID,
						TaskTitle: task.Title,
						Reasons:   reasons,
					})
				}
			}
		}
	}

	return violations
}

func isDedicatedTestTask(task llm.TaskSpec) bool {
	if len(task.TargetFiles) == 0 || len(task.TargetFiles) > 2 {
		return false
	}
	for _, f := range task.TargetFiles {
		lower := strings.ToLower(strings.TrimSpace(f))
		if !(strings.HasSuffix(lower, "_test.go") || strings.Contains(lower, ".test.") || strings.Contains(lower, ".spec.")) {
			return false
		}
	}
	return true
}

// FormatAtomicityError formats atomicity violations into an actionable bounce-back error.
func FormatAtomicityError(violations []AtomicityViolation) error {
	if len(violations) == 0 {
		return nil
	}
	var sb strings.Builder
	sb.WriteString("5-Minute MR Rule atomicity gate rejected oversized task(s):\n")
	for _, v := range violations {
		sb.WriteString("- ")
		sb.WriteString(v.String())
		sb.WriteString("\n")
	}
	sb.WriteString("Decompose each flagged task into 2-5 atomic sub-tasks (max 1-2 files, <=150 lines, 1 clear behavioral change, and explicit acceptance_criteria per task) and re-submit strix_orchestrator_draft_plan.")
	return fmt.Errorf("%s", sb.String())
}

