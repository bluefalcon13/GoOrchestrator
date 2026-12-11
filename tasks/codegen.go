package tasks

import (
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"go-orchestrator/llm"
)

// CodeGenParams represents the optional JSON configuration passed in TaskSpec.Params for code_gen.
type CodeGenParams struct {
	Language string `json:"language,omitempty"`
	Filename string `json:"filename,omitempty"`
	Package  string `json:"package,omitempty"`
}

// CodeGenHandler synthesizes source code artifacts using the Small Task Model.
type CodeGenHandler struct {
	client llm.LLMClient
}

// NewCodeGenHandler creates a new CodeGenHandler.
func NewCodeGenHandler(client llm.LLMClient) *CodeGenHandler {
	return &CodeGenHandler{client: client}
}

func (h *CodeGenHandler) Description() string {
	return "Synthesizes production source code, unit tests, and interface implementations based on upstream contracts."
}

// WorkerBlockedError is returned when a worker explicitly rejects a task
// in single-pass Emit-or-Reject mode due to missing preconditions.
type WorkerBlockedError struct {
	MissingPreconditions []string
}

func (e *WorkerBlockedError) Error() string {
	return fmt.Sprintf("worker rejected task preconditions: %s", strings.Join(e.MissingPreconditions, "; "))
}

type codeGenFile struct {
	Path     string `json:"path"`
	Language string `json:"language"`
	Content  string `json:"content"`
}

type codeGenResponse struct {
	Status               string        `json:"status,omitempty"`
	MissingPreconditions []string      `json:"missing_preconditions,omitempty"`
	Files                []codeGenFile `json:"files"`
	Notes                string        `json:"notes"`
}

// Execute fulfills the TaskHandler interface for code generation.
func (h *CodeGenHandler) Execute(ctx context.Context, input TaskInput) (TaskOutput, error) {
	var params CodeGenParams
	if len(input.Params) > 0 && string(input.Params) != "null" {
		_ = json.Unmarshal(input.Params, &params)
	}
	if params.Language == "" {
		params.Language = "go"
	}

	// Prepare upstream summary
	var upstreamSummary strings.Builder
	for id, out := range input.UpstreamOutputs {
		upstreamSummary.WriteString(fmt.Sprintf("--- Upstream Task %s Output ---\n%s\n\n", id, out))
	}

	// Metadata for mock and structured tracing
	meta := map[string]string{
		llm.MetaTaskID:          input.TaskID,
		llm.MetaTitle:           input.Title,
		llm.MetaDescription:     input.Description,
		llm.MetaLanguage:        params.Language,
		llm.MetaFileName:        params.Filename,
		llm.MetaPackage:         params.Package,
		llm.MetaAttempt:         strconv.Itoa(input.Attempt),
		llm.MetaHasFeedback:      strconv.FormatBool(len(input.Feedback) > 0),
		llm.MetaHasClarification: strconv.FormatBool(len(input.Clarifications) > 0),
		llm.MetaUpstream:        strings.Join(mapKeys(input.UpstreamOutputs), ", "),
	}

	var prompt strings.Builder
	prompt.WriteString(fmt.Sprintf("Task ID: %s\nTitle: %s\nTarget Language: %s\n\n", input.TaskID, input.Title, params.Language))
	if params.Package != "" {
		prompt.WriteString(fmt.Sprintf("Package: %s\n", params.Package))
	}
	if params.Filename != "" {
		prompt.WriteString(fmt.Sprintf("Preferred Filename: %s\n", params.Filename))
	}
	prompt.WriteString(fmt.Sprintf("Description:\n%s\n\n", input.Description))

	if input.ProjectContract.ModulePath != "" || len(input.ProjectContract.PackageLayout) > 0 || len(input.ProjectContract.Standards) > 0 {
		prompt.WriteString("## Project Contract:\n")
		if input.ProjectContract.ModulePath != "" {
			prompt.WriteString(fmt.Sprintf("- Go Module Path: %s\n", input.ProjectContract.ModulePath))
		}
		if len(input.ProjectContract.PackageLayout) > 0 {
			prompt.WriteString(fmt.Sprintf("- Package Layout: %s\n", strings.Join(input.ProjectContract.PackageLayout, ", ")))
		}
		for _, s := range input.ProjectContract.Standards {
			prompt.WriteString(fmt.Sprintf("- Standard: %s\n", s))
		}
		prompt.WriteString("\n")
	}

	if len(input.TargetFiles) > 0 {
		prompt.WriteString(fmt.Sprintf("Target Files: %s\n", strings.Join(input.TargetFiles, ", ")))
	}
	if len(input.AcceptanceCriteria) > 0 {
		prompt.WriteString("## Acceptance Criteria:\n")
		for _, ac := range input.AcceptanceCriteria {
			prompt.WriteString(fmt.Sprintf("- %s\n", ac))
		}
		prompt.WriteString("\n")
	}

	if upstreamSummary.Len() > 0 {
		prompt.WriteString("## Upstream Contracts and Artifacts:\n")
		prompt.WriteString(upstreamSummary.String())
	}

	if len(input.UpstreamExports) > 0 {
		prompt.WriteString("## Already-Defined Symbols in Upstream/Same-Package Files (DO NOT REDECLARE):\n")
		files := make([]string, 0, len(input.UpstreamExports))
		for f := range input.UpstreamExports {
			files = append(files, f)
		}
		sort.Strings(files)
		for _, f := range files {
			if len(input.UpstreamExports[f]) > 0 {
				prompt.WriteString(fmt.Sprintf("- %s: %s\n", f, strings.Join(input.UpstreamExports[f], ", ")))
			}
		}
		prompt.WriteString("CRITICAL: Do NOT redeclare any of these types, interfaces, functions, constants, or vars in the same package. Reuse them directly with their exact signatures from the upstream files above.\n\n")
	}

	if len(input.Feedback) > 0 {
		prompt.WriteString("## Prior Reviewer Feedback (MUST BE ADDRESSED):\n")
		for _, fb := range input.Feedback {
			prompt.WriteString(fmt.Sprintf("- %s\n", fb))
		}
		prompt.WriteString("\n")
	}

	if len(input.Clarifications) > 0 {
		prompt.WriteString("## User Clarifications:\n")
		for _, c := range input.Clarifications {
			prompt.WriteString(fmt.Sprintf("- %s\n", c))
		}
		prompt.WriteString("\n")
	}

	if strings.EqualFold(params.Language, "go") {
		mod := strings.TrimSpace(input.ProjectContract.ModulePath)
		if mod == "" {
			mod = "app"
		}
		prompt.WriteString(fmt.Sprintf("Go Module & Import Rules: NEVER use placeholder import paths such as 'your_project/...', 'your-module/...', or 'project/...'. Use module path %q (or the module path from upstream artifacts if present, e.g. '%s/internal/...'). Every imported package must be valid and consistent across files.\nGo Syntax Rule: opening braces '{' MUST be on the same line as func/if/for/struct declarations (never place '{' on a new line after ')').\n\n", mod, mod))
	}

	prompt.WriteString(`Output Format (Raw Fenced File Blocks — Single-Pass Emit-or-Reject):
If all preconditions are satisfied, emit one or more files using EXACTLY this header + fenced code block format (do NOT wrap the response in JSON):
=== FILE: relative/path/to/file.go ===
` + "```go" + `
<complete, valid, unescaped source code>
` + "```" + `

If a required upstream interface, module path, or specification is genuinely missing and blocks implementation, respond ONLY with:
BLOCKED: <concise semicolon-separated list of missing preconditions>`)

	resp, err := h.client.Complete(ctx, llm.CompletionRequest{
		Messages: []llm.Message{
			{
				Role:    llm.RoleSystem,
				Content: "You are a concise, expert systems software engineer. Synthesize clean, idiomatic, production-ready code without placeholders, stubs, or unnecessary verbosity. Follow the requested output format strictly.",
			},
			{
				Role:    llm.RoleUser,
				Content: prompt.String(),
			},
		},
		Temperature: 0.1,
		MaxTokens:   8192,
		JSONMode:    false,
		Tag:         llm.TagWorkerCodeGen,
		Metadata:    meta,
	})
	if err != nil {
		return TaskOutput{}, fmt.Errorf("code_gen execution failed: %w", err)
	}

	trimmedResp := strings.TrimSpace(resp.Content)
	if len(trimmedResp) >= 8 && strings.EqualFold(trimmedResp[:8], "BLOCKED:") {
		rawReasons := strings.Split(strings.TrimSpace(trimmedResp[8:]), ";")
		var reasons []string
		for _, r := range rawReasons {
			if tr := strings.TrimSpace(r); tr != "" {
				reasons = append(reasons, tr)
			}
		}
		if len(reasons) == 0 {
			reasons = []string{"worker reported blocked preconditions"}
		}
		return TaskOutput{}, &WorkerBlockedError{MissingPreconditions: reasons}
	}

	if fencedFiles := parseFencedFileBlocks(resp.Content); len(fencedFiles) > 0 {
		return TaskOutput{
			Content:   resp.Content,
			Artifacts: fencedFiles,
			Metadata: map[string]any{
				"file_count": len(fencedFiles),
				"format":     "fenced_blocks",
			},
		}, nil
	}

	parsed, err := llm.DecodeJSON[codeGenResponse](resp.Content)
	if err == nil && strings.EqualFold(strings.TrimSpace(parsed.Status), "blocked") && len(parsed.MissingPreconditions) > 0 {
		return TaskOutput{}, &WorkerBlockedError{MissingPreconditions: parsed.MissingPreconditions}
	}
	if err != nil {
		if files, arrErr := llm.DecodeJSON[[]codeGenFile](resp.Content); arrErr == nil && len(files) > 0 {
			parsed.Files = files
			err = nil
		}
	}
	artifacts := make(map[string]string)
	if err == nil && len(parsed.Files) > 0 {
		for _, f := range parsed.Files {
			artifacts[f.Path] = f.Content
		}
		return TaskOutput{
			Content:   resp.Content,
			Artifacts: artifacts,
			Metadata: map[string]any{
				"file_count": len(parsed.Files),
				"notes":      parsed.Notes,
			},
		}, nil
	}
	if strings.HasPrefix(trimmedResp, "{") || strings.HasPrefix(trimmedResp, "[") {
		if err != nil {
			return TaskOutput{}, fmt.Errorf("worker returned malformed JSON code_gen response: %w", err)
		}
		return TaskOutput{}, fmt.Errorf("worker returned JSON code_gen response with empty files array")
	}

	// Fallback if unstructured single file
	path := params.Filename
	if path == "" {
		path = "generated_code." + params.Language
	}
	artifacts[path] = stripSingleFence(trimmedResp)

	return TaskOutput{
		Content:   resp.Content,
		Artifacts: artifacts,
		Metadata: map[string]any{
			"raw_unstructured": true,
		},
	}, nil
}

func mapKeys[K comparable, V any](m map[K]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, fmt.Sprint(k))
	}
	return keys
}

var fileHeaderRE = regexp.MustCompile(`(?m)^[ \t]*===\s*FILE:\s*([^\r\n=]+?)\s*===[ \t]*$`)

func parseFencedFileBlocks(raw string) map[string]string {
	matches := fileHeaderRE.FindAllStringSubmatchIndex(raw, -1)
	if len(matches) == 0 {
		return nil
	}
	files := make(map[string]string, len(matches))
	for i, loc := range matches {
		path := strings.TrimSpace(raw[loc[2]:loc[3]])
		if path == "" {
			continue
		}
		blockStart := loc[1]
		blockEnd := len(raw)
		if i+1 < len(matches) {
			blockEnd = matches[i+1][0]
		}
		section := strings.TrimSpace(raw[blockStart:blockEnd])
		if code, ok := extractFirstFenceBody(section); ok {
			files[path] = code
		} else if section != "" {
			files[path] = section + "\n"
		}
	}
	return files
}

func extractFirstFenceBody(section string) (string, bool) {
	openIdx := strings.Index(section, "```")
	if openIdx < 0 {
		return "", false
	}
	afterOpen := section[openIdx+3:]
	nl := strings.IndexByte(afterOpen, '\n')
	if nl < 0 {
		return "", false
	}
	bodyStart := afterOpen[nl+1:]
	closeIdx := strings.LastIndex(bodyStart, "```")
	if closeIdx < 0 {
		return bodyStart, true
	}
	body := strings.TrimRight(bodyStart[:closeIdx], "\r\n")
	return body + "\n", true
}

func stripSingleFence(s string) string {
	if body, ok := extractFirstFenceBody(s); ok {
		return body
	}
	return s
}

