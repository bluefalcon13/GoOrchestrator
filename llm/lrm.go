package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"sort"
	"strconv"
	"strings"
	"time"
)

// LRMPersonaEngine wraps a single Large Reasoning Model client and lets it
// wear different "hats": each call selects a Persona (system prompt +
// sampling profile) and a structured output contract, decodes the JSON
// response into a strongly-typed Go value, validates it, and runs a bounded
// self-repair loop when the model violates the contract.
//
// LRMPersonaEngine is stateless apart from its immutable configuration and is
// safe for concurrent use.
type LRMPersonaEngine struct {
	client         LLMClient
	personas       map[Hat]Persona
	model          string
	repairAttempts int
	log            *slog.Logger
}

// LRMOption customises an LRMPersonaEngine.
type LRMOption func(*LRMPersonaEngine)

// NewLRMPersonaEngine wraps client with multi-hat persona capabilities.
func NewLRMPersonaEngine(client LLMClient, opts ...LRMOption) *LRMPersonaEngine {
	e := &LRMPersonaEngine{
		client:         client,
		personas:       DefaultPersonas(),
		repairAttempts: 2,
		log:            slog.Default(),
	}
	for _, opt := range opts {
		opt(e)
	}
	return e
}

// Persona returns the active profile for a hat.
func (e *LRMPersonaEngine) Persona(h Hat) Persona {
	return e.personas[h]
}

type hatCall struct {
	hat      Hat
	tag      string
	contract string
	prompt   string
	history  []Message
	meta     map[string]string
}

// wear executes one structured call under a given hat.
func wear[T any](ctx context.Context, e *LRMPersonaEngine, call hatCall, validate func(*T) error) (T, error) {
	var zero T
	persona := e.Persona(call.hat)
	msgs := make([]Message, 0, len(call.history)+2)
	msgs = append(msgs, Message{Role: RoleSystem, Content: persona.systemMessage(call.contract)})
	msgs = append(msgs, call.history...)
	msgs = append(msgs, Message{Role: RoleUser, Content: call.prompt})

	start := time.Now()
	for attempt := 0; ; attempt++ {
		resp, err := e.client.Complete(ctx, CompletionRequest{
			Model:       e.model,
			Messages:    msgs,
			Temperature: persona.Temperature,
			MaxTokens:   persona.MaxTokens,
			JSONMode:    true,
			Tag:         call.tag,
			Metadata:    call.meta,
		})
		if err != nil {
			return zero, fmt.Errorf("%s hat: %w", call.hat, err)
		}
		out, perr := DecodeJSON[T](resp.Content)
		if perr == nil && validate != nil {
			perr = validate(&out)
		}
		if perr == nil {
			e.log.Debug("lrm hat call complete", "hat", call.hat, "attempts", attempt+1,
				"tokens", resp.Usage.TotalTokens, "elapsed", time.Since(start))
			return out, nil
		}
		if attempt >= e.repairAttempts {
			return zero, fmt.Errorf("%s hat: invalid structured output after %d attempt(s): %w", call.hat, attempt+1, perr)
		}
		e.log.Warn("lrm contract violation, requesting repair", "hat", call.hat, "attempt", attempt+1, "err", perr)
		msgs = append(msgs,
			Message{Role: RoleAssistant, Content: resp.Content},
			Message{Role: RoleUser, Content: fmt.Sprintf(
				"Your previous response was rejected: %v. Respond again with ONLY a single valid JSON object that satisfies the output contract.", perr)},
		)
	}
}

// ---------------------------------------------------------------------------
// Conversational hat
// ---------------------------------------------------------------------------

// Converse answers a user chat message (or classifies it as a new directive).
func (e *LRMPersonaEngine) Converse(ctx context.Context, in ConversationInput) (ConversationReply, error) {
	var b strings.Builder
	b.WriteString("## System state snapshot\n")
	b.WriteString(orNone(in.StateSummary))
	if in.FocusPlanID != "" {
		fmt.Fprintf(&b, "\n\nThe user is currently focused on plan %q.", in.FocusPlanID)
	}
	b.WriteString("\n\n## User message\n")
	b.WriteString(in.Message)

	return wear(ctx, e, hatCall{
		hat:      HatConversational,
		tag:      TagConversational,
		contract: contractConversation,
		prompt:   b.String(),
		history:  in.History,
		meta:     map[string]string{MetaMessage: in.Message, MetaStateSummary: in.StateSummary},
	}, func(r *ConversationReply) error {
		r.Reply = strings.TrimSpace(r.Reply)
		r.Directive = strings.TrimSpace(r.Directive)
		switch r.Intent {
		case "":
			r.Intent = IntentAnswer
		case IntentAnswer, IntentDraftPlan:
		default:
			return fmt.Errorf("intent must be %q or %q, got %q", IntentAnswer, IntentDraftPlan, r.Intent)
		}
		if r.Intent == IntentAnswer && r.Reply == "" {
			return errors.New("reply must not be empty")
		}
		if r.Intent == IntentDraftPlan && r.Directive == "" {
			r.Directive = strings.TrimSpace(in.Message)
		}
		return nil
	})
}

// InterpretClarification (Conversational hat) folds a user's answer into an
// amended, self-contained task specification.
func (e *LRMPersonaEngine) InterpretClarification(ctx context.Context, in ClarificationInput) (ClarificationInterpretation, error) {
	var b strings.Builder
	b.WriteString("Operation: clarification.\n\n## Paused task\n")
	writeTaskSpec(&b, in.Task)
	fmt.Fprintf(&b, "\n## What failed\n%s\n\n## Question asked\n%s\n", orNone(in.Explanation), orNone(in.Question))
	writeList(&b, "Reviewer feedback so far", in.Feedback)
	fmt.Fprintf(&b, "\n## User's answer\n%s\n", in.Answer)

	return wear(ctx, e, hatCall{
		hat:      HatConversational,
		tag:      TagClarification,
		contract: contractClarification,
		prompt:   b.String(),
		meta: map[string]string{
			MetaTaskID: in.Task.ID, MetaTitle: in.Task.Title, MetaDescription: in.Task.Description,
			MetaQuestion: in.Question, MetaAnswer: in.Answer,
		},
	}, func(r *ClarificationInterpretation) error {
		r.AmendedDescription = strings.TrimSpace(r.AmendedDescription)
		if r.AmendedDescription == "" {
			return errors.New("amended_description must not be empty")
		}
		if strings.TrimSpace(r.Acknowledgement) == "" {
			r.Acknowledgement = "Your clarification was applied and the task has been resumed."
		}
		return nil
	})
}

// ---------------------------------------------------------------------------
// Planner hat
// ---------------------------------------------------------------------------

// DraftPlan converts a directive into a hierarchical Epic/Story/Task plan.
func (e *LRMPersonaEngine) DraftPlan(ctx context.Context, in PlanningInput) (PlanSpec, error) {
	var b strings.Builder
	b.WriteString("## Registered task types (task_type must be one of these)\n")
	types := make([]string, 0, len(in.Capabilities))
	for _, c := range in.Capabilities {
		fmt.Fprintf(&b, "- %s: %s\n", c.TaskType, c.Description)
		types = append(types, c.TaskType)
	}
	if len(in.Capabilities) == 0 {
		b.WriteString("(none registered)\n")
	}
	if in.StateSummary != "" {
		fmt.Fprintf(&b, "\n## Existing system state (for context only)\n%s\n", truncate(in.StateSummary, 3000))
	}
	fmt.Fprintf(&b, "\n## Directive\n%s\n", in.Directive)
	if in.PreviousDraft != nil {
		prev, _ := json.MarshalIndent(in.PreviousDraft, "", "  ")
		fmt.Fprintf(&b, "\n## Previous draft (rejected by structural validation)\n%s\n", truncate(string(prev), 12000))
		writeList(&b, "Validation problems to fix", in.ValidationProblems)
	}

	return wear(ctx, e, hatCall{
		hat:      HatPlanner,
		tag:      TagPlanner,
		contract: contractPlan,
		prompt:   b.String(),
		meta: map[string]string{
			MetaDirective: in.Directive,
			MetaTaskTypes: strings.Join(types, ","),
		},
	}, func(p *PlanSpec) error {
		if len(p.Epics) == 0 || p.TaskCount() == 0 {
			return errors.New("plan must contain at least one epic with at least one task")
		}
		if strings.TrimSpace(p.Title) == "" {
			p.Title = truncate(in.Directive, 80)
		}
		if strings.TrimSpace(p.Objective) == "" {
			p.Objective = in.Directive
		}
		return nil
	})
}

// ---------------------------------------------------------------------------
// Project Manager hat
// ---------------------------------------------------------------------------

// Triage decides how to remediate an escalated task.
func (e *LRMPersonaEngine) Triage(ctx context.Context, in TriageInput) (Remediation, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "## Plan objective\n%s\n\n## Location\nEpic: %s\nStory: %s\n\n## Escalated task\n",
		orNone(in.PlanObjective), orNone(in.EpicTitle), orNone(in.StoryTitle))
	writeTaskSpec(&b, in.Task)
	fmt.Fprintf(&b, "\n## Escalation\nReason: %s\nAttempts used: %d of %d\n", in.Reason, in.Attempts, in.MaxAttempts)
	if in.LastError != "" {
		fmt.Fprintf(&b, "Last execution error: %s\n", in.LastError)
	}
	writeList(&b, "Reviewer feedback history", in.Feedback)
	writeList(&b, "Clarifications already provided by the user", in.Clarifications)
	if in.LastOutput != "" {
		fmt.Fprintf(&b, "\n## Last worker output (truncated)\n%s\n", truncate(in.LastOutput, 6000))
	}
	b.WriteString("\n## Registered task types\n")
	for _, c := range in.Capabilities {
		fmt.Fprintf(&b, "- %s: %s\n", c.TaskType, c.Description)
	}
	fmt.Fprintf(&b, "\n## Existing plan task IDs\n%s\n", strings.Join(in.ExistingTaskIDs, ", "))
	if in.CanSplit {
		b.WriteString("\nSplitting IS permitted for this task.\n")
	} else {
		b.WriteString("\nSplitting is NOT permitted for this task (maximum decomposition depth reached). Choose clarify or fail.\n")
	}

	return wear(ctx, e, hatCall{
		hat:      HatProjectManager,
		tag:      TagProjectManager,
		contract: contractRemediation,
		prompt:   b.String(),
		meta: map[string]string{
			MetaTaskID: in.Task.ID, MetaTitle: in.Task.Title, MetaDescription: in.Task.Description,
			MetaTaskType: in.Task.TaskType, MetaReason: in.Reason, MetaCanSplit: strconv.FormatBool(in.CanSplit),
			MetaFeedback: lastOf(in.Feedback), MetaAttempt: strconv.Itoa(in.Attempts),
		},
	}, func(r *Remediation) error {
		r.Action = RemediationAction(strings.ToLower(strings.TrimSpace(string(r.Action))))
		switch r.Action {
		case ActionSplit:
			if !in.CanSplit {
				return errors.New("action split is not permitted for this task; choose clarify or fail")
			}
			if len(r.SubTasks) < 1 {
				return errors.New("action split requires at least one sub_task")
			}
		case ActionClarify:
			if strings.TrimSpace(r.Question) == "" {
				return errors.New("action clarify requires a non-empty question")
			}
		case ActionFail:
		default:
			return fmt.Errorf("action must be split, clarify or fail; got %q", r.Action)
		}
		return nil
	})
}

// ---------------------------------------------------------------------------
// Reviewer hat
// ---------------------------------------------------------------------------

// DecomposeEpic (Tech Lead hat) decomposes a single vertical-slice Epic into
// Stories and atomic 5-Minute MR Tasks under the shared ProjectContract.
func (e *LRMPersonaEngine) DecomposeEpic(ctx context.Context, in EpicDecompositionInput) (EpicSpec, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "## Plan\nTitle: %s\nObjective: %s\n", orNone(in.PlanTitle), orNone(in.PlanObjective))
	if in.Contract.ModulePath != "" || len(in.Contract.PackageLayout) > 0 || len(in.Contract.Standards) > 0 {
		b.WriteString("\n## Project Contract\n")
		if in.Contract.ModulePath != "" {
			fmt.Fprintf(&b, "Go Module Path: %s\n", in.Contract.ModulePath)
		}
		writeList(&b, "Package layout", in.Contract.PackageLayout)
		writeList(&b, "Standards", in.Contract.Standards)
	}
	fmt.Fprintf(&b, "\n## Epic to Decompose\nID: %s\nTitle: %s\nDescription: %s\n",
		orNone(in.Epic.ID), orNone(in.Epic.Title), orNone(in.Epic.Description))
	if len(in.Capabilities) > 0 {
		b.WriteString("\n## Registered task types\n")
		for _, c := range in.Capabilities {
			fmt.Fprintf(&b, "- %s: %s\n", c.TaskType, c.Description)
		}
	}
	writeList(&b, "Existing task IDs (do NOT reuse; may be referenced in depends_on)", in.ExistingTaskIDs)

	return wear(ctx, e, hatCall{
		hat:      HatTechLead,
		tag:      TagTechLead,
		contract: contractEpic,
		prompt:   b.String(),
		meta:     map[string]string{MetaTitle: in.Epic.Title, MetaDirective: in.PlanObjective},
	}, validateEpicSpec(in.Epic.ID, in.Epic.Title))
}

// ReconcileEpic (Tech Lead hat) performs a fast delta adjustment on a
// speculatively pre-decomposed Epic N+1 when Epic N's actual files or exported
// Go symbols diverged from expectations.
func (e *LRMPersonaEngine) ReconcileEpic(ctx context.Context, in EpicReconcileInput) (EpicSpec, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "Operation: fast delta reconcile for Epic %q.\n\n", orNone(in.DraftEpic.Title))
	fmt.Fprintf(&b, "## Plan\nTitle: %s\nObjective: %s\n", orNone(in.PlanTitle), orNone(in.PlanObjective))
	if in.Contract.ModulePath != "" || len(in.Contract.PackageLayout) > 0 || len(in.Contract.Standards) > 0 {
		b.WriteString("\n## Project Contract\n")
		if in.Contract.ModulePath != "" {
			fmt.Fprintf(&b, "Go Module Path: %s\n", in.Contract.ModulePath)
		}
		writeList(&b, "Package layout", in.Contract.PackageLayout)
		writeList(&b, "Standards", in.Contract.Standards)
	}
	if in.DriftReason != "" {
		fmt.Fprintf(&b, "\n## Detected Drift\n%s\n", in.DriftReason)
	}
	writeList(&b, "Actual files produced by previous Epic", in.PrevEpicFiles)
	if len(in.PrevEpicExports) > 0 {
		b.WriteString("\n## Actual Go exports from previous Epic\n")
		files := make([]string, 0, len(in.PrevEpicExports))
		for f := range in.PrevEpicExports {
			files = append(files, f)
		}
		sort.Strings(files)
		for _, f := range files {
			fmt.Fprintf(&b, "- %s: %s\n", f, strings.Join(in.PrevEpicExports[f], ", "))
		}
	}
	if len(in.Capabilities) > 0 {
		b.WriteString("\n## Registered task types\n")
		for _, c := range in.Capabilities {
			fmt.Fprintf(&b, "- %s: %s\n", c.TaskType, c.Description)
		}
	}
	writeList(&b, "Existing task IDs (do NOT reuse; may be referenced in depends_on)", in.ExistingTaskIDs)
	draftJSON, _ := json.MarshalIndent(in.DraftEpic, "", "  ")
	fmt.Fprintf(&b, "\n## Draft Epic to Reconcile\n%s\n", truncate(string(draftJSON), 8000))
	b.WriteString("\nMinimally adjust file paths, imports, symbol names, or depends_on in the Draft Epic so it aligns with the actual files/exports above while keeping every task atomic (5-Minute MR Rule).\n")

	return wear(ctx, e, hatCall{
		hat:      HatTechLead,
		tag:      TagTechLead,
		contract: contractEpic,
		prompt:   b.String(),
		meta:     map[string]string{MetaTitle: in.DraftEpic.Title, MetaDirective: in.PlanObjective},
	}, validateEpicSpec(in.DraftEpic.ID, in.DraftEpic.Title))
}

func validateEpicSpec(defaultID, defaultTitle string) func(*EpicSpec) error {
	return func(ep *EpicSpec) error {
		if ep.ID == "" {
			ep.ID = defaultID
		}
		if ep.Title == "" {
			ep.Title = defaultTitle
		}
		if len(ep.Stories) == 0 {
			return errors.New("epic must contain at least one story")
		}
		taskCount := 0
		for i := range ep.Stories {
			for j := range ep.Stories[i].Tasks {
				ep.Stories[i].Tasks[j].TaskType = NormalizeTaskType(ep.Stories[i].Tasks[j].TaskType)
			}
			taskCount += len(ep.Stories[i].Tasks)
		}
		if taskCount == 0 {
			return errors.New("epic must contain at least one task")
		}
		return nil
	}
}

// Review validates a task output against its acceptance criteria.
func (e *LRMPersonaEngine) Review(ctx context.Context, in ReviewInput) (ReviewVerdict, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "## Plan objective\n%s\n", orNone(in.PlanObjective))
	if in.ProjectContract.ModulePath != "" {
		fmt.Fprintf(&b, "\n## Project Contract\nGo Module Path: %s\n", in.ProjectContract.ModulePath)
		writeList(&b, "Standards", in.ProjectContract.Standards)
	}
	fmt.Fprintf(&b, "\n## Location\nEpic: %s\nStory: %s\n\n## Task under review (attempt %d of %d)\n",
		orNone(in.EpicTitle), orNone(in.StoryTitle), in.Attempt, in.MaxAttempts)
	writeTaskSpec(&b, in.Task)
	if len(in.UpstreamExports) > 0 {
		b.WriteString("\n## Upstream symbols already defined by prerequisite tasks (same-package/imported symbols — do NOT reject for referencing these without redefining them)\n")
		files := make([]string, 0, len(in.UpstreamExports))
		for f := range in.UpstreamExports {
			files = append(files, f)
		}
		sort.Strings(files)
		for _, f := range files {
			if len(in.UpstreamExports[f]) > 0 {
				fmt.Fprintf(&b, "- %s: %s\n", f, strings.Join(in.UpstreamExports[f], ", "))
			}
		}
	}
	writeList(&b, "Feedback given on previous attempts", in.PriorFeedback)
	writeList(&b, "User clarifications", in.Clarifications)
	fmt.Fprintf(&b, "\n## Worker output\n%s\n", orNone(in.Output))

	return wear(ctx, e, hatCall{
		hat:      HatReviewer,
		tag:      TagReviewer,
		contract: contractReview,
		prompt:   b.String(),
		meta: map[string]string{
			MetaTaskID: in.Task.ID, MetaTitle: in.Task.Title, MetaDescription: in.Task.Description,
			MetaOutput: in.Output, MetaAttempt: strconv.Itoa(in.Attempt),
			MetaHasClarification: strconv.FormatBool(len(in.Clarifications) > 0),
		},
	}, func(v *ReviewVerdict) error {
		v.normalize()
		return nil
	})
}

// ---------------------------------------------------------------------------
// prompt helpers
// ---------------------------------------------------------------------------

func writeTaskSpec(b *strings.Builder, t TaskSpec) {
	fmt.Fprintf(b, "ID: %s\nTitle: %s\nType: %s\nDescription:\n%s\n", t.ID, t.Title, t.TaskType, orNone(t.Description))
	writeList(b, "Acceptance criteria", t.AcceptanceCriteria)
	if len(t.Params) > 0 && string(t.Params) != "null" {
		fmt.Fprintf(b, "Params: %s\n", truncate(string(t.Params), 2000))
	}
}

func writeList(b *strings.Builder, title string, items []string) {
	if len(items) == 0 {
		return
	}
	fmt.Fprintf(b, "\n%s:\n", title)
	for _, it := range items {
		fmt.Fprintf(b, "- %s\n", it)
	}
}

func orNone(s string) string {
	if strings.TrimSpace(s) == "" {
		return "(none)"
	}
	return s
}

func lastOf(items []string) string {
	if len(items) == 0 {
		return ""
	}
	return items[len(items)-1]
}

