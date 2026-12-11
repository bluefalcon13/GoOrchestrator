package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"

	"go-orchestrator/engine"
	"go-orchestrator/llm"
	"go-orchestrator/rag"
	"go-orchestrator/tasks"
)

const (
	defaultChunkSize   = 1000
	defaultEventTimout = 10 * time.Second
)

// OrchestratorContext holds the core engine glue shared by ADK tools and MCP endpoints.
type OrchestratorContext struct {
	EventCh      chan any
	WorkerRouter *engine.WorkerRouter
	RAGClient    rag.Client
	Registry     *tasks.Registry
	LRM          *llm.LRMPersonaEngine
}

// ----------------------------------------------------------------------------
// Shared Tool Argument Schemas
// ----------------------------------------------------------------------------

type RAGSearchArgs struct {
	Query      string `json:"query" jsonschema:"The search query to match against indexed logs and code"`
	Collection string `json:"collection,omitempty" jsonschema:"Collection name (defaults to 'default_corpus')"`
	TopK       int    `json:"top_k,omitempty" jsonschema:"Number of top reranked matches (default: 5)"`
}

type IngestFileArgs struct {
	FilePath   string `json:"file_path,omitempty" jsonschema:"Local path to the file on disk (e.g. 'data/game.log' or '/data/game.log')"`
	Path       string `json:"path,omitempty" jsonschema:"Alias for file_path"`
	Content    string `json:"content,omitempty" jsonschema:"Raw string content (optional; if omitted or pointing to a file, file_path is used)"`
	Collection string `json:"collection,omitempty" jsonschema:"Qdrant collection name (default: 'default_corpus')"`
	Source     string `json:"source,omitempty" jsonschema:"Source identifier (default: file path or 'inline_upload')"`
	ChunkSize  int    `json:"chunk_size,omitempty" jsonschema:"Character chunk size (default: 1000)"`
}

type DraftPlanArgs struct {
	PlanID          string              `json:"plan_id,omitempty" jsonschema:"Optional existing plan ID to revise or update in-place"`
	Title           string              `json:"title" jsonschema:"Descriptive title of the plan"`
	Objective       string              `json:"objective" jsonschema:"Detailed directive or objective describing what to build or analyze"`
	ProjectContract llm.ProjectContract `json:"project_contract,omitempty" jsonschema:"Shared architectural contract (module_path, package_layout, standards)"`
	Epics           []llm.EpicSpec      `json:"epics" jsonschema:"Hierarchical list of Epics, Stories, and Tasks forming an acyclic DAG. Tasks can be exploratory ('rag_index', 'rag_search', 'extract') or implementation ('code_gen')"`
}

type ApprovePlanArgs struct {
	PlanID            string `json:"plan_id" jsonschema:"Deterministic ID of the draft plan to approve for execution"`
	WaitForCompletion *bool  `json:"wait_for_completion,omitempty" jsonschema:"Block until the plan reaches a terminal state (default: true)"`
	TimeoutSeconds    int    `json:"timeout_seconds,omitempty" jsonschema:"Max seconds to wait for completion before returning current status (default: 240, max: 270)"`
}

type GetPlanStatusArgs struct {
	PlanID      string `json:"plan_id" jsonschema:"Deterministic ID of the plan to inspect"`
	WaitSeconds *int   `json:"wait_seconds,omitempty" jsonschema:"Max seconds to long-poll if the plan is still running (default: 180, 0 for immediate snapshot)"`
}

type UpdateTaskArgs struct {
	PlanID        string `json:"plan_id" jsonschema:"ID of the plan containing the task"`
	TaskID        string `json:"task_id" jsonschema:"ID of the task to update/remediate"`
	Clarification string `json:"clarification" jsonschema:"Updated instructions, targeted sample patterns, or guidance to resolve failures"`
}

type ListWorkersArgs struct{}

// ----------------------------------------------------------------------------
// Shared Execution Methods (Single Source of Truth for ADK + MCP)
// ----------------------------------------------------------------------------

func (o OrchestratorContext) sendEvent(ctx context.Context, ev any) error {
	if o.EventCh == nil {
		return fmt.Errorf("orchestrator event bus is not configured")
	}
	timer := time.NewTimer(defaultEventTimout)
	defer timer.Stop()
	select {
	case o.EventCh <- ev:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return fmt.Errorf("timed out sending command to orchestrator event loop")
	}
}

func waitReply[T any](ctx context.Context, ch <-chan T) (T, error) {
	var zero T
	timer := time.NewTimer(defaultEventTimout)
	defer timer.Stop()
	select {
	case res := <-ch:
		return res, nil
	case <-ctx.Done():
		return zero, ctx.Err()
	case <-timer.C:
		return zero, fmt.Errorf("timed out waiting for orchestrator reply")
	}
}

// ExecuteRAGSearch performs dense vector retrieval + cross-encoder reranking.
func (o OrchestratorContext) ExecuteRAGSearch(ctx context.Context, in RAGSearchArgs) (string, error) {
	if o.RAGClient == nil {
		return "", fmt.Errorf("RAG client is not configured")
	}
	coll := strings.TrimSpace(in.Collection)
	if coll == "" {
		coll = "default_corpus"
	}
	topK := in.TopK
	if topK <= 0 {
		topK = 5
	}
	candidateLimit := max(topK*2, 25)

	searchCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()

	results, err := o.RAGClient.SearchAndRerank(searchCtx, coll, in.Query, candidateLimit, topK)
	if err != nil {
		if strings.Contains(err.Error(), "404") || strings.Contains(err.Error(), "not found") || strings.Contains(err.Error(), "doesn't exist") {
			return fmt.Sprintf("Collection %q not found or empty. Ingest files first using ingest_file(collection=%q, ...).", coll, coll), nil
		}
		return "", fmt.Errorf("search failed: %w", err)
	}
	if len(results) == 0 {
		return fmt.Sprintf("No relevant matches found in collection %q for query %q.", coll, in.Query), nil
	}

	var sb strings.Builder
	for i, r := range results {
		fmt.Fprintf(&sb, "[%d] Score: %.3f | Source: %s\n%s\n\n", i+1, r.Score, r.Source, r.Text)
	}
	return sb.String(), nil
}

// ExecuteIngestFile streams a disk file or indexes inline text into Qdrant.
func (o OrchestratorContext) ExecuteIngestFile(ctx context.Context, in IngestFileArgs) (string, error) {
	if o.RAGClient == nil {
		return "", fmt.Errorf("RAG client is not configured")
	}
	coll := strings.TrimSpace(in.Collection)
	if coll == "" {
		coll = "default_corpus"
	}
	cs := in.ChunkSize
	if cs <= 0 {
		cs = defaultChunkSize
	}

	resolvedPath := strings.TrimSpace(in.FilePath)
	if resolvedPath == "" {
		resolvedPath = strings.TrimSpace(in.Path)
	}

	// Polymorphic check: if Content or Source looks like a path to an existing file, stream it.
	if resolvedPath == "" {
		for _, candidate := range []string{in.Content, in.Source} {
			cand := strings.TrimSpace(candidate)
			if len(cand) > 0 && len(cand) < 500 && strings.Contains(cand, ".") {
				if p, ok := resolveExistingPath(cand); ok {
					resolvedPath = p
					break
				}
			}
		}
	}

	ingestCtx, cancel := context.WithTimeout(ctx, 15*time.Minute)
	defer cancel()

	if resolvedPath != "" {
		// Auto-repathing: if client passed a Windows/workspace path, check /data/<basename>.
		if _, err := os.Stat(resolvedPath); os.IsNotExist(err) {
			if repathed, ok := resolveExistingPath(resolvedPath); ok {
				log.Printf("[Ingest] Auto-repathing tool input %q -> %q", resolvedPath, repathed)
				resolvedPath = repathed
			}
		}
		numChunks, err := o.RAGClient.IndexFile(ingestCtx, coll, resolvedPath, cs)
		if err != nil {
			return "", fmt.Errorf("streaming file ingest error for %q: %w", resolvedPath, err)
		}
		if isCachedDataFile(resolvedPath) {
			if rmErr := os.Remove(resolvedPath); rmErr == nil {
				log.Printf("[Ingest] Auto-cleaned cached file %q after Qdrant indexing", resolvedPath)
			}
		}
		return fmt.Sprintf("Successfully indexed %d chunks from file %s into collection %q (zero-RAM stream).", numChunks, resolvedPath, coll), nil
	}

	if len(in.Content) > 0 {
		src := strings.TrimSpace(in.Source)
		if src == "" {
			src = "inline_upload"
		}
		numChunks, err := o.RAGClient.IndexText(ingestCtx, coll, in.Content, src, cs)
		if err != nil {
			return "", fmt.Errorf("text ingest error: %w", err)
		}
		return fmt.Sprintf("Successfully indexed %d chunks from %s into collection %q.", numChunks, src, coll), nil
	}

	return "", fmt.Errorf("neither file_path nor content was provided for ingestion")
}

func isCachedDataFile(p string) bool {
	cleaned := filepath.ToSlash(filepath.Clean(p))
	base := filepath.Base(cleaned)
	// Only auto-delete anonymous ephemeral interception dumps (intercepted_*.txt).
	// Keep named user files (e.g. game.log, errors.log) so subsequent tasks and queries can access them.
	return (strings.HasPrefix(cleaned, "/data/") || strings.HasPrefix(cleaned, "data/")) && strings.HasPrefix(base, "intercepted_")
}

func resolveExistingPath(raw string) (string, bool) {
	if _, err := os.Stat(raw); err == nil {
		return raw, true
	}
	trimmed := strings.TrimPrefix(raw, "/")
	for _, prefix := range []string{"/data/", "data/", "./data/", "./"} {
		cand := prefix + trimmed
		if _, err := os.Stat(cand); err == nil {
			return cand, true
		}
	}
	cleanBase := filepath.Base(strings.ReplaceAll(raw, "\\", "/"))
	if cleanBase != "." && cleanBase != "/" && cleanBase != "" {
		for _, prefix := range []string{"/data", "data", "./data"} {
			cand := filepath.Join(prefix, cleanBase)
			if _, err := os.Stat(cand); err == nil {
				return cand, true
			}
		}
	}
	return "", false
}

var modulePathHintRE = regexp.MustCompile("(?i)\\bmodule\\s+['\"`]([a-zA-Z0-9._/-]+)['\"`]")

func inferModulePathFromSpec(spec llm.PlanSpec) string {
	for _, e := range spec.Epics {
		for _, s := range e.Stories {
			for _, t := range s.Tasks {
				if m := modulePathHintRE.FindStringSubmatch(t.Description); len(m) == 2 {
					return m[1]
				}
				for _, ac := range t.AcceptanceCriteria {
					if m := modulePathHintRE.FindStringSubmatch(ac); len(m) == 2 {
						return m[1]
					}
				}
			}
		}
	}
	return ""
}

func wireEntrypointDependencies(spec *llm.PlanSpec) {
	for i := range spec.Epics {
		var libTaskIDs []string
		for _, s := range spec.Epics[i].Stories {
			for _, t := range s.Tasks {
				if llm.NormalizeTaskType(t.TaskType) != "code_gen" || t.ID == "" {
					continue
				}
				isMain := false
				isTestOnly := len(t.TargetFiles) > 0
				for _, tf := range t.TargetFiles {
					base := strings.ToLower(filepath.Base(strings.TrimSpace(tf)))
					if base == "main.go" {
						isMain = true
					}
					if !strings.HasSuffix(base, "_test.go") {
						isTestOnly = false
					}
				}
				if !isMain && !isTestOnly {
					libTaskIDs = append(libTaskIDs, t.ID)
				}
			}
		}
		if len(libTaskIDs) == 0 {
			continue
		}
		for j := range spec.Epics[i].Stories {
			for k := range spec.Epics[i].Stories[j].Tasks {
				t := &spec.Epics[i].Stories[j].Tasks[k]
				if len(t.DependsOn) > 0 || llm.NormalizeTaskType(t.TaskType) != "code_gen" {
					continue
				}
				isMain := false
				for _, tf := range t.TargetFiles {
					if strings.EqualFold(filepath.Base(strings.TrimSpace(tf)), "main.go") {
						isMain = true
						break
					}
				}
				if isMain {
					for _, depID := range libTaskIDs {
						if depID != t.ID {
							t.DependsOn = append(t.DependsOn, depID)
						}
					}
				}
			}
		}
	}
}

// ExecuteDraftPlan validates and registers a draft DAG plan awaiting approval.
func (o OrchestratorContext) ExecuteDraftPlan(ctx context.Context, planSpec llm.PlanSpec) (string, error) {
	if strings.TrimSpace(planSpec.Contract.ModulePath) == "" {
		if inferred := inferModulePathFromSpec(planSpec); inferred != "" {
			planSpec.Contract.ModulePath = inferred
		} else {
			planSpec.Contract.ModulePath = llm.DefaultModulePath(planSpec.Title)
		}
	}

	// Staggered Planning: decompose Epic 0 synchronously if empty, and leave
	// subsequent empty Epics deferred for 1-Epic Lookahead Pipelining during execution.
	if o.LRM != nil && o.Registry != nil && len(planSpec.Epics) > 0 && countEpicTasks(planSpec.Epics[0]) == 0 {
		capsMap := o.Registry.Capabilities()
		capList := make([]llm.Capability, 0, len(capsMap))
		for k, desc := range capsMap {
			capList = append(capList, llm.Capability{TaskType: k, Description: desc})
		}
		decomposed, err := o.LRM.DecomposeEpic(ctx, llm.EpicDecompositionInput{
			PlanTitle:     planSpec.Title,
			PlanObjective: planSpec.Objective,
			Contract:      planSpec.Contract,
			Epic:          planSpec.Epics[0],
			Capabilities:  capList,
		})
		if err != nil {
			return "", fmt.Errorf("tech lead decomposition failed for epic %q: %w", planSpec.Epics[0].ID, err)
		}
		planSpec.Epics[0] = decomposed
	}

	wireEntrypointDependencies(&planSpec)

	if _, err := engine.ValidatePlanSpec(planSpec, o.Registry); err != nil {
		return "", fmt.Errorf("plan validation failed: %w", err)
	}
	if violations := engine.CheckPlanAtomicity(planSpec); len(violations) > 0 {
		return "", engine.FormatAtomicityError(violations)
	}

	replyCh := make(chan engine.CommandResult, 1)
	if err := o.sendEvent(ctx, engine.StoreDraftPlanCommand{Plan: planSpec, ReplyCh: replyCh}); err != nil {
		return "", err
	}
	cmdRes, err := waitReply(ctx, replyCh)
	if err != nil {
		return "", err
	}
	if !cmdRes.Success {
		return "", fmt.Errorf("failed to save draft: %s", cmdRes.Message)
	}

	planID := planSpec.ID
	if strID, ok := cmdRes.Data.(string); ok && strID != "" {
		planID = strID
	} else if pSpec, ok := cmdRes.Data.(llm.PlanSpec); ok && pSpec.ID != "" {
		planID = pSpec.ID
	}

	return fmt.Sprintf(
		"DRAFT PLAN CREATED (ID: %s)\nStatus: Draft (Awaiting User Approval)\nObjective: %s\n"+
			"Present this plan to the user for review and wait for explicit approval. "+
			"Do NOT write files or implement these tasks yourself. "+
			"Once approved, call strix_orchestrator_approve_plan (ADK: approve_plan) with plan_id: %q.",
		planID, planSpec.Objective, planID,
	), nil
}

// ExecuteApprovePlan moves a drafted plan into active DAG execution and, by default,
// blocks until the plan reaches a terminal state (Completed, Failed, AwaitingClarification, Blocked, Paused)
// or the wait timeout elapses.
func (o OrchestratorContext) ExecuteApprovePlan(ctx context.Context, in ApprovePlanArgs) (string, error) {
	planID := strings.TrimSpace(in.PlanID)
	if planID == "" {
		return "", fmt.Errorf("plan_id is required")
	}

	replyCh := make(chan engine.CommandResult, 1)
	if err := o.sendEvent(ctx, engine.SeedPlanEvent{PlanID: planID, RawJSON: "", ReplyCh: replyCh}); err != nil {
		return "", err
	}
	cmdRes, err := waitReply(ctx, replyCh)
	if err != nil {
		return "", err
	}
	if !cmdRes.Success {
		return "", fmt.Errorf("approval failed: %s", cmdRes.Message)
	}
	if resolvedID, ok := cmdRes.Data.(string); ok && resolvedID != "" {
		planID = resolvedID
	}

	waitForCompletion := true
	if in.WaitForCompletion != nil {
		waitForCompletion = *in.WaitForCompletion
	}
	if !waitForCompletion {
		return fmt.Sprintf(
			"Plan %s APPROVED and now executing autonomously in the background on the Strix Orchestrator worker fleet (GPU/NPU).\n"+
				"IMPORTANT: Do NOT write code, create files, or execute these tasks locally yourself while the plan is running — the orchestrator workers are already executing and reviewing them.\n"+
				"Poll progress via strix_orchestrator_get_execution_status (ADK: get_plan_status) with plan_id=%q until the plan status reaches 'Completed', then write the synthesized files from each task's 'artifacts' map into the local workspace.",
			planID, planID,
		), nil
	}

	timeoutSec := in.TimeoutSeconds
	if timeoutSec <= 0 {
		timeoutSec = 240
	}
	if timeoutSec > 270 {
		timeoutSec = 270
	}

	plan, err := o.waitForPlanStatus(ctx, planID, time.Duration(timeoutSec)*time.Second)
	if err != nil {
		return "", err
	}
	if isTerminalPlanStatus(plan.Status) {
		if plan.Status != engine.PlanStatusCompleted {
			return formatFailedOrPausedPlanSummary(plan), nil
		}
		outBytes, _ := json.MarshalIndent(plan, "", "  ")
		return fmt.Sprintf("Plan %s reached terminal state: %s\n%s", planID, plan.Status, string(outBytes)), nil
	}
	return formatRunningPlanSummary(plan, timeoutSec), nil
}

// ExecuteGetPlanStatus returns a JSON snapshot of a plan's live execution state,
// long-polling up to WaitSeconds (default 180s) if the plan is still active.
func (o OrchestratorContext) ExecuteGetPlanStatus(ctx context.Context, in GetPlanStatusArgs) (string, error) {
	planID := strings.TrimSpace(in.PlanID)
	if planID == "" {
		return "", fmt.Errorf("plan_id is required")
	}

	waitSec := 180
	if in.WaitSeconds != nil {
		if *in.WaitSeconds <= 0 {
			waitSec = 180
		} else if *in.WaitSeconds < 30 {
			waitSec = 30
		} else if *in.WaitSeconds > 240 {
			waitSec = 240
		} else {
			waitSec = *in.WaitSeconds
		}
	}

	plan, err := o.waitForPlanStatus(ctx, planID, time.Duration(waitSec)*time.Second)
	if err != nil {
		return "", err
	}
	if !isTerminalPlanStatus(plan.Status) {
		return formatRunningPlanSummary(plan, waitSec), nil
	}
	if plan.Status != engine.PlanStatusCompleted {
		return formatFailedOrPausedPlanSummary(plan), nil
	}
	outBytes, _ := json.MarshalIndent(plan, "", "  ")
	return string(outBytes), nil
}

func formatRunningPlanSummary(plan *engine.PlanNode, waitedSec int) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Plan %s is still %s after %ds.\n", plan.ID, plan.Status, waitedSec)
	sb.WriteString("Task progress (artifacts omitted until plan completes):\n")
	for _, epic := range plan.Epics {
		for _, story := range epic.Stories {
			for _, task := range story.Tasks {
				fmt.Fprintf(&sb, "- %s (%s): %s (attempts=%d)\n", task.ID, task.Title, task.Status, task.Attempts)
			}
		}
	}
	fmt.Fprintf(&sb,
		"ACTION REQUIRED: Execution is NOT finished. Do NOT summarize or conclude yet. "+
			"Call strix_orchestrator_get_execution_status(plan_id=%q, wait_seconds=180) now to continue waiting until status reaches 'Completed'.",
		plan.ID,
	)
	return sb.String()
}

func formatFailedOrPausedPlanSummary(plan *engine.PlanNode) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Plan %s reached terminal state: %s (artifacts omitted).\n", plan.ID, plan.Status)
	for _, epic := range plan.Epics {
		for _, story := range epic.Stories {
			for _, task := range story.Tasks {
				fmt.Fprintf(&sb, "- %s (%s): %s (attempts=%d)\n", task.ID, task.Title, task.Status, task.Attempts)
				if task.LastError != "" {
					fmt.Fprintf(&sb, "  last_error: %s\n", task.LastError)
				}
				if len(task.FeedbackHistory) > 0 {
					fmt.Fprintf(&sb, "  last_feedback: %s\n", task.FeedbackHistory[len(task.FeedbackHistory)-1])
				}
				if task.PendingQuestion != "" {
					fmt.Fprintf(&sb, "  pending_question: %s\n", task.PendingQuestion)
				}
			}
		}
	}
	fmt.Fprintf(&sb, "Use strix_orchestrator_update_task(plan_id=%q, task_id=..., clarification=...) to remediate any failed/paused task, then poll with strix_orchestrator_get_execution_status.", plan.ID)
	return sb.String()
}

func countEpicTasks(ep llm.EpicSpec) int {
	n := 0
	for _, s := range ep.Stories {
		n += len(s.Tasks)
	}
	return n
}

func isTerminalPlanStatus(st engine.PlanStatus) bool {
	switch st {
	case engine.PlanStatusCompleted,
		engine.PlanStatusFailed,
		engine.PlanStatusAwaitingClarification,
		engine.PlanStatusBlocked,
		engine.PlanStatusPaused:
		return true
	default:
		return false
	}
}

func (o OrchestratorContext) queryPlanOnce(ctx context.Context, planID string) (*engine.PlanNode, error) {
	replyCh := make(chan engine.GetPlanResult, 1)
	if err := o.sendEvent(ctx, engine.GetPlanQuery{PlanID: planID, ReplyCh: replyCh}); err != nil {
		return nil, err
	}
	res, err := waitReply(ctx, replyCh)
	if err != nil {
		return nil, err
	}
	if !res.Found {
		return nil, fmt.Errorf("plan %q not found", planID)
	}
	return res.Plan, nil
}

func (o OrchestratorContext) waitForPlanStatus(ctx context.Context, planID string, maxWait time.Duration) (*engine.PlanNode, error) {
	plan, err := o.queryPlanOnce(ctx, planID)
	if err != nil {
		return nil, err
	}
	if isTerminalPlanStatus(plan.Status) || maxWait <= 0 {
		return plan, nil
	}

	deadline := time.NewTimer(maxWait)
	defer deadline.Stop()
	ticker := time.NewTicker(1 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return plan, ctx.Err()
		case <-deadline.C:
			return plan, nil
		case <-ticker.C:
			latest, qErr := o.queryPlanOnce(ctx, planID)
			if qErr != nil {
				return plan, qErr
			}
			plan = latest
			if isTerminalPlanStatus(plan.Status) {
				return plan, nil
			}
		}
	}
}

// ExecuteListWorkers returns a JSON snapshot of registered worker nodes.
func (o OrchestratorContext) ExecuteListWorkers() (string, error) {
	if o.WorkerRouter == nil {
		return "[]", nil
	}
	workers := o.WorkerRouter.ListWorkers()
	outBytes, _ := json.MarshalIndent(workers, "", "  ")
	return string(outBytes), nil
}

// ExecuteUpdateTask resolves clarification or supplies corrected guidance for a task, restarting background execution.
func (o OrchestratorContext) ExecuteUpdateTask(ctx context.Context, in UpdateTaskArgs) (string, error) {
	planID := strings.TrimSpace(in.PlanID)
	taskID := strings.TrimSpace(in.TaskID)
	clarification := strings.TrimSpace(in.Clarification)
	if planID == "" || taskID == "" {
		return "", fmt.Errorf("plan_id and task_id are required")
	}

	replyCh := make(chan engine.CommandResult, 1)
	ev := engine.ClarificationResolvedEvent{
		PlanID: planID,
		TaskID: taskID,
		Interpretation: llm.ClarificationInterpretation{
			Acknowledgement:    fmt.Sprintf("Clarification applied to task %s", taskID),
			AmendedDescription: clarification,
		},
		Answer:  clarification,
		ReplyCh: replyCh,
	}
	if err := o.sendEvent(ctx, ev); err != nil {
		return "", err
	}
	res, err := waitReply(ctx, replyCh)
	if err != nil {
		return "", err
	}
	if !res.Success {
		return "", fmt.Errorf("failed to update task: %s", res.Message)
	}
	return fmt.Sprintf("Task %s in plan %s updated and resumed in background: %s", taskID, planID, res.Message), nil
}

// ----------------------------------------------------------------------------
// ADK functiontool Wrappers
// ----------------------------------------------------------------------------

func NewRAGSearchTool(oCtx OrchestratorContext) (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "rag_search",
		Description: "Search indexed logs, documents, and code in the local vector database using dense embeddings + cross-encoder reranking.",
	}, func(ctx agent.Context, in RAGSearchArgs) (string, error) {
		return oCtx.ExecuteRAGSearch(ctx, in)
	})
}

func NewIngestFileTool(oCtx OrchestratorContext) (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "ingest_file",
		Description: "Polymorphic RAG indexer: stream-index a file from disk by file_path (e.g. '/data/game.log') or raw text by content into local Qdrant.",
	}, func(ctx agent.Context, in IngestFileArgs) (string, error) {
		return oCtx.ExecuteIngestFile(ctx, in)
	})
}

func NewDraftPlanTool(oCtx OrchestratorContext) (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "draft_plan",
		Description: "Submit, validate, or revise a proposed DAG plan without executing it. If plan_id is provided, updates an existing draft in-place. Tasks can be exploratory (rag_index, rag_search, extract) or implementation (code_gen).",
	}, func(ctx agent.Context, in DraftPlanArgs) (string, error) {
		return oCtx.ExecuteDraftPlan(ctx, llm.PlanSpec{
			ID:        strings.TrimSpace(in.PlanID),
			Title:     in.Title,
			Objective: in.Objective,
			Contract:  in.ProjectContract,
			Epics:     in.Epics,
		})
	})
}

func NewApprovePlanTool(oCtx OrchestratorContext) (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "approve_plan",
		Description: "Approve a previously drafted plan to start autonomous background DAG execution on the Strix Orchestrator worker fleet (GPU/NPU). Do NOT execute or write files for tasks locally after calling this; monitor progress with get_plan_status.",
	}, func(ctx agent.Context, in ApprovePlanArgs) (string, error) {
		return oCtx.ExecuteApprovePlan(ctx, in)
	})
}

func NewGetPlanStatusTool(oCtx OrchestratorContext) (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "get_plan_status",
		Description: "Inspect live execution progress, worker task outputs/artifacts, reviewer scores, and retries for a plan.",
	}, func(ctx agent.Context, in GetPlanStatusArgs) (string, error) {
		return oCtx.ExecuteGetPlanStatus(ctx, in)
	})
}

func NewUpdateTaskTool(oCtx OrchestratorContext) (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "update_task",
		Description: "Remediate a failed, timed-out, or paused task by providing updated guidance, lean sample lines, or corrected instructions. Resets attempts and restarts background execution without manual takeover.",
	}, func(ctx agent.Context, in UpdateTaskArgs) (string, error) {
		return oCtx.ExecuteUpdateTask(ctx, in)
	})
}

func NewListWorkersTool(oCtx OrchestratorContext) (tool.Tool, error) {
	return functiontool.New(functiontool.Config{
		Name:        "list_workers",
		Description: "Inspect registered worker nodes (local GPU, local Ryzen AI NPU, and remote GPUs like 9070XT), queue depth, and status.",
	}, func(ctx agent.Context, in ListWorkersArgs) (string, error) {
		return oCtx.ExecuteListWorkers()
	})
}

// BuildTools compiles the complete ADK tool suite for the agent.
func BuildTools(oCtx OrchestratorContext) ([]tool.Tool, error) {
	var tools []tool.Tool

	if oCtx.RAGClient != nil {
		tSearch, err := NewRAGSearchTool(oCtx)
		if err != nil {
			return nil, err
		}
		tIngest, err := NewIngestFileTool(oCtx)
		if err != nil {
			return nil, err
		}
		tools = append(tools, tSearch, tIngest)
	}

	tDraft, err := NewDraftPlanTool(oCtx)
	if err != nil {
		return nil, err
	}
	tApprove, err := NewApprovePlanTool(oCtx)
	if err != nil {
		return nil, err
	}
	tStatus, err := NewGetPlanStatusTool(oCtx)
	if err != nil {
		return nil, err
	}
	tUpdate, err := NewUpdateTaskTool(oCtx)
	if err != nil {
		return nil, err
	}
	tools = append(tools, tDraft, tApprove, tStatus, tUpdate)

	if oCtx.WorkerRouter != nil {
		tWorkers, err := NewListWorkersTool(oCtx)
		if err != nil {
			return nil, err
		}
		tools = append(tools, tWorkers)
	}

	return tools, nil
}
