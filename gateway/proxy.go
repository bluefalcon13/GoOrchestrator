package gateway

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"go-orchestrator/engine"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// GatewayConfig tunes the proxy's behavior.
type GatewayConfig struct {
	TargetBaseURL     string // e.g. "http://code-assistant:8000"
	DataDir           string // e.g. "/data"
	MaxInlineBytes    int    // e.g. 32 * 1024 (32KB threshold for user attachments)
	MaxLocalToolBytes int    // e.g. 32 * 1024 (32KB cap for local client tool outputs)
	MaxOrchToolBytes  int    // e.g. 96 * 1024 (96KB cap for orchestrator MCP tool outputs)
	HeadPreviewLines  int    // e.g. 25 lines included in local/omission previews
	MaxHistoryTurns   int    // e.g. 16 messages before rolling history compaction triggers
	PlanQuery         func(ctx context.Context, planID string) (*engine.PlanNode, bool)
	ActivePlans       func(ctx context.Context) []*engine.PlanNode
}

// ProxyGateway intercepts OpenAI-compatible chat completion requests,
// protects vLLM's context window from oversized files/tool outputs, and
// separates local workspace workflows from orchestrator/RAG caching.
type ProxyGateway struct {
	cfg          GatewayConfig
	targetURL    *url.URL
	reverseProxy *httputil.ReverseProxy
	httpClient   *http.Client

	fileContentRegex   *regexp.Regexp
	fileTagRegex       *regexp.Regexp
	folderContentRegex *regexp.Regexp
	codeFenceRegex     *regexp.Regexp
	fenceTitleRegex    *regexp.Regexp
	intentRegex        *regexp.Regexp
	thoughtRegex       *regexp.Regexp
	planRegex          *regexp.Regexp

	cacheMu      sync.RWMutex
	cachedHashes map[string][32]byte
}

// NewProxyGateway creates and initializes the gateway proxy.
func NewProxyGateway(cfg GatewayConfig) (*ProxyGateway, error) {
	if cfg.DataDir == "" {
		cfg.DataDir = "/data"
	}
	if cfg.MaxInlineBytes <= 0 {
		cfg.MaxInlineBytes = 32 * 1024
	}
	if cfg.MaxLocalToolBytes <= 0 {
		cfg.MaxLocalToolBytes = 32 * 1024
	}
	if cfg.MaxOrchToolBytes <= 0 {
		cfg.MaxOrchToolBytes = 96 * 1024
	}
	if cfg.HeadPreviewLines <= 0 {
		cfg.HeadPreviewLines = 25
	}
	if cfg.MaxHistoryTurns <= 0 {
		cfg.MaxHistoryTurns = 16
	}

	targetURL, err := url.Parse(strings.TrimRight(cfg.TargetBaseURL, "/"))
	if err != nil {
		return nil, fmt.Errorf("invalid target base URL %q: %w", cfg.TargetBaseURL, err)
	}

	if err := os.MkdirAll(cfg.DataDir, 0755); err != nil {
		return nil, fmt.Errorf("create data dir %q: %w", cfg.DataDir, err)
	}

	return &ProxyGateway{
		cfg:          cfg,
		targetURL:    targetURL,
		reverseProxy: httputil.NewSingleHostReverseProxy(targetURL),
		httpClient: &http.Client{
			Transport: &http.Transport{
				Proxy: http.ProxyFromEnvironment,
				DialContext: (&net.Dialer{
					Timeout:   30 * time.Second,
					KeepAlive: 30 * time.Second,
				}).DialContext,
				ForceAttemptHTTP2:     false,
				MaxIdleConns:          100,
				IdleConnTimeout:       90 * time.Second,
				TLSHandshakeTimeout:   10 * time.Second,
				ExpectContinueTimeout: 1 * time.Second,
			},
			Timeout: 0, // No overall timeout to allow persistent SSE streaming
		},
		fileContentRegex:   regexp.MustCompile(`(?s)<file_content\s+path=["']([^"']+)["']>([\s\S]*?)</file_content>`),
		fileTagRegex:       regexp.MustCompile(`(?s)<file\s+path=["']([^"']+)["']>([\s\S]*?)</file>`),
		folderContentRegex: regexp.MustCompile(`(?s)<folder_content\s+path=["']([^"']+)["']>([\s\S]*?)</folder_content>`),
		codeFenceRegex:     regexp.MustCompile("(?s)```([^\\n`]+)\\n([\\s\\S]*?)\\n```"),
		fenceTitleRegex:    regexp.MustCompile(`title=["']([^"']+)["']`),
		intentRegex:        regexp.MustCompile(`(?i)\b(orchestrator|strix_orchestrator|ingest|rag|qdrant|embed|corpus|upload|index)\b`),
		thoughtRegex:       regexp.MustCompile(`(?s)<(thought|think)>([\s\S]*?)</(thought|think)>`),
		planRegex:          regexp.MustCompile(`(?i)\b(plan-[a-z0-9_-]+)\b`),
		cachedHashes:       make(map[string][32]byte),
	}, nil
}

// RegisterRoutes registers the /v1/chat/completions and /v1/models endpoints on the mux.
func (p *ProxyGateway) RegisterRoutes(mux *http.ServeMux) {
	mux.HandleFunc("POST /v1/chat/completions", p.handleChatCompletions)
	mux.HandleFunc("POST /chat/completions", p.handleChatCompletions)
	mux.HandleFunc("GET /v1/models", p.handleProxyGeneric)
	mux.HandleFunc("GET /models", p.handleProxyGeneric)
}

func (p *ProxyGateway) handleProxyGeneric(w http.ResponseWriter, r *http.Request) {
	r.Host = p.targetURL.Host
	p.reverseProxy.ServeHTTP(w, r)
}

// handleChatCompletions intercepts incoming requests, protects vLLM's context window
// without corrupting system/assistant turns or local refactors, and forwards losslessly.
func (p *ProxyGateway) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	bodyBytes, err := io.ReadAll(r.Body)
	_ = r.Body.Close()
	if err != nil {
		http.Error(w, fmt.Sprintf("read request body: %v", err), http.StatusBadRequest)
		return
	}

	var raw map[string]any
	if err := json.Unmarshal(bodyBytes, &raw); err != nil {
		p.forwardRequest(w, r, bodyBytes)
		return
	}

	outPayload := bodyBytes
	if p.processRequestPayload(raw) {
		if reEncoded, err := json.Marshal(raw); err == nil {
			outPayload = reEncoded
			log.Printf("[Gateway Proxy] Slimmed payload: %d bytes -> %d bytes", len(bodyBytes), len(outPayload))
		}
	}

	stream, _ := raw["stream"].(bool)
	promptPlanID := p.planRegex.FindString(string(bodyBytes))

	if stream && p.cfg.PlanQuery != nil {
		p.forwardStreamingWithLiveFeed(w, r, outPayload, promptPlanID)
		return
	}

	p.forwardRequest(w, r, outPayload)
}

// processRequestPayload inspects and transforms a parsed OpenAI chat completion payload in place.
// It returns true if any message content was modified.
func (p *ProxyGateway) processRequestPayload(raw map[string]any) bool {
	messages, ok := raw["messages"].([]any)
	if !ok || len(messages) == 0 {
		return false
	}

	modified := false

	// 1. Strip historical internal monologue (<thought> / <think>) and reasoning_content from past assistant turns.
	// Only affects older turns (idx < len(messages)-1) so an in-flight thought is never clipped prematurely.
	for idx := 0; idx < len(messages)-1; idx++ {
		msgMap, ok := messages[idx].(map[string]any)
		if !ok {
			continue
		}
		if role, _ := msgMap["role"].(string); role == "assistant" {
			if _, hasRC := msgMap["reasoning_content"]; hasRC {
				delete(msgMap, "reasoning_content")
				modified = true
			}
			if _, hasR := msgMap["reasoning"]; hasR {
				delete(msgMap, "reasoning")
				modified = true
			}
			if p.rewriteMessageText(msgMap, func(text string) string {
				if p.thoughtRegex.MatchString(text) {
					cleaned := strings.TrimSpace(p.thoughtRegex.ReplaceAllString(text, ""))
					if cleaned == "" {
						return "[Prior step reasoning concluded]"
					}
					return cleaned
				}
				return text
			}) {
				modified = true
			}
		}
	}

	// 2. Index assistant tool_call IDs -> function names so OpenAI role=="tool" messages can be resolved.
	toolCallNames := collectToolCallNames(messages)

	// 3. Compute per-user-message intent from prompt-only text (stripping inline file/folder bodies)
	// and propagate later-turn RAG/orchestrator intent backwards to earlier attachments.
	userOrchIntent := p.computeUserOrchIntents(messages)

	for idx, m := range messages {
		msgMap, ok := m.(map[string]any)
		if !ok {
			continue
		}
		role, _ := msgMap["role"].(string)

		switch role {
		case "system", "developer":
			continue

		case "assistant":
			// If message is in middle history (> 6 turns back), supersede oversized code fences
			if idx < len(messages)-6 {
				if p.supersedeOlderCodeFences(msgMap) {
					modified = true
				}
			}

		case "tool":
			toolName, _ := msgMap["name"].(string)
			if toolName == "" {
				if callID, _ := msgMap["tool_call_id"].(string); callID != "" {
					toolName = toolCallNames[callID]
				}
			}
			lowerTool := strings.ToLower(toolName)
			isOrchTool := strings.Contains(lowerTool, "orchestrator") || strings.Contains(lowerTool, "strix")

			if p.rewriteMessageText(msgMap, func(text string) string {
				return p.processToolContent(text, isOrchTool)
			}) {
				modified = true
			}

		case "user":
			isOrchIntent := userOrchIntent[idx]
			if p.rewriteMessageText(msgMap, func(text string) string {
				return p.processUserContent(text, isOrchIntent)
			}) {
				modified = true
			}
			// If message is in middle history (> 6 turns back), supersede oversized code fences
			if idx < len(messages)-6 {
				if p.supersedeOlderCodeFences(msgMap) {
					modified = true
				}
			}
		}
	}

	// 4. Compact historical messages if total message count overflows MaxHistoryTurns.
	if compacted, ok := p.compactHistoricalMessages(messages); ok {
		raw["messages"] = compacted
		modified = true
	}

	return modified
}

func (p *ProxyGateway) supersedeOlderCodeFences(msgMap map[string]any) bool {
	return p.rewriteMessageText(msgMap, func(text string) string {
		if !p.codeFenceRegex.MatchString(text) {
			return text
		}
		return p.codeFenceRegex.ReplaceAllStringFunc(text, func(match string) string {
			if len(match) > 400 {
				sub := p.codeFenceRegex.FindStringSubmatch(match)
				lang := "code"
				if len(sub) >= 2 && sub[1] != "" {
					lang = sub[1]
				}
				return fmt.Sprintf("```%s\n// [Historical code block omitted — current state active in later turns]\n```", lang)
			}
			return match
		})
	})
}

// compactHistoricalMessages compresses older turns into a high-density summary when history overflows MaxHistoryTurns.
// It rigorously respects OpenAI tool_calls boundaries so orphan tool responses never break vLLM schema validation.
func (p *ProxyGateway) compactHistoricalMessages(messages []any) ([]any, bool) {
	if len(messages) <= p.cfg.MaxHistoryTurns || len(messages) <= 6 {
		return messages, false
	}

	hasSystem := false
	var systemMsg any
	startIdx := 0
	if m0, ok := messages[0].(map[string]any); ok {
		role, _ := m0["role"].(string)
		if role == "system" || role == "developer" {
			hasSystem = true
			systemMsg = m0
			startIdx = 1
		}
	}

	recentTarget := 8
	if recentTarget >= len(messages)-startIdx {
		return messages, false
	}

	cutoff := len(messages) - recentTarget

	// Ensure tool-call boundary safety:
	// If messages[cutoff] is a tool response, walk backwards until we include the assistant message that launched it.
	for cutoff > startIdx {
		m, ok := messages[cutoff].(map[string]any)
		if !ok {
			break
		}
		role, _ := m["role"].(string)
		if role == "tool" {
			cutoff--
			continue
		}
		break
	}

	if cutoff <= startIdx {
		return messages, false
	}

	// Extract high-level topics from discarded middle user turns
	olderCount := cutoff - startIdx
	var topics []string
	for i := startIdx; i < cutoff; i++ {
		m, ok := messages[i].(map[string]any)
		if !ok {
			continue
		}
		role, _ := m["role"].(string)
		if role == "user" {
			txt := p.extractPromptOnlyText(m)
			txt = strings.TrimSpace(txt)
			if txt != "" {
				lines := strings.Split(txt, "\n")
				first := strings.TrimSpace(lines[0])
				if len(first) > 80 {
					first = first[:77] + "..."
				}
				if first != "" {
					topics = append(topics, first)
				}
			}
		}
	}

	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("<HISTORICAL_CONTEXT_SUMMARY>\n[Compacted %d earlier conversational turns to preserve token budget. Key topics covered:\n", olderCount))
	maxTopics := 5
	if len(topics) > maxTopics {
		topics = topics[len(topics)-maxTopics:]
	}
	for _, top := range topics {
		sb.WriteString(fmt.Sprintf(" - %s\n", top))
	}
	sb.WriteString("Active workflow and immediate context continue in the following turns.]\n</HISTORICAL_CONTEXT_SUMMARY>")

	summaryMsg := map[string]any{
		"role":    "user",
		"content": sb.String(),
	}

	newMsgs := make([]any, 0, len(messages)-olderCount+2)
	if hasSystem {
		newMsgs = append(newMsgs, systemMsg)
	}
	newMsgs = append(newMsgs, summaryMsg)
	newMsgs = append(newMsgs, messages[cutoff:]...)

	log.Printf("[Gateway Proxy] Compacted history: %d messages -> %d messages (omitted %d middle turns)", len(messages), len(newMsgs), olderCount)
	return newMsgs, true
}

func collectToolCallNames(messages []any) map[string]string {
	names := make(map[string]string)
	for _, m := range messages {
		msgMap, ok := m.(map[string]any)
		if !ok {
			continue
		}
		role, _ := msgMap["role"].(string)
		if role != "assistant" {
			continue
		}
		tcs, ok := msgMap["tool_calls"].([]any)
		if !ok {
			continue
		}
		for _, tc := range tcs {
			tcMap, ok := tc.(map[string]any)
			if !ok {
				continue
			}
			id, _ := tcMap["id"].(string)
			fnMap, _ := tcMap["function"].(map[string]any)
			fnName, _ := fnMap["name"].(string)
			if id != "" && fnName != "" {
				names[id] = fnName
			}
		}
	}
	return names
}

func (p *ProxyGateway) computeUserOrchIntents(messages []any) []bool {
	msgIntent := make([]bool, len(messages))
	for i, m := range messages {
		msgMap, ok := m.(map[string]any)
		if !ok {
			continue
		}
		role, _ := msgMap["role"].(string)
		if role != "user" {
			continue
		}
		promptOnly := p.extractPromptOnlyText(msgMap)
		if promptOnly != "" && p.intentRegex.MatchString(promptOnly) {
			msgIntent[i] = true
		}
	}

	// Suffix OR: if any later user turn invokes RAG/orchestrator, earlier user attachments
	// are eligible for orchestrator-first handling and caching.
	effective := make([]bool, len(messages))
	seenFutureOrch := false
	for i := len(messages) - 1; i >= 0; i-- {
		if msgIntent[i] {
			seenFutureOrch = true
		}
		effective[i] = seenFutureOrch
	}
	return effective
}

func (p *ProxyGateway) extractPromptOnlyText(msgMap map[string]any) string {
	var sb strings.Builder
	appendClean := func(s string) {
		if s == "" {
			return
		}
		s = p.fileContentRegex.ReplaceAllString(s, " ")
		s = p.fileTagRegex.ReplaceAllString(s, " ")
		s = p.folderContentRegex.ReplaceAllString(s, " ")
		s = p.codeFenceRegex.ReplaceAllStringFunc(s, func(match string) string {
			sub := p.codeFenceRegex.FindStringSubmatch(match)
			if len(sub) >= 3 {
				if _, ok := p.extractFenceFilePath(sub[1]); ok {
					return " "
				}
			}
			return match
		})
		sb.WriteString(s)
		sb.WriteByte('\n')
	}

	if strContent, ok := msgMap["content"].(string); ok {
		appendClean(strContent)
	} else if arrContent, ok := msgMap["content"].([]any); ok {
		for _, part := range arrContent {
			partMap, ok := part.(map[string]any)
			if !ok {
				continue
			}
			if textStr, ok := partMap["text"].(string); ok {
				appendClean(textStr)
			}
		}
	}
	return sb.String()
}

func (p *ProxyGateway) rewriteMessageText(msgMap map[string]any, transform func(string) string) bool {
	changed := false
	if strContent, ok := msgMap["content"].(string); ok {
		if updated := transform(strContent); updated != strContent {
			msgMap["content"] = updated
			changed = true
		}
		return changed
	}
	if arrContent, ok := msgMap["content"].([]any); ok {
		for _, part := range arrContent {
			partMap, ok := part.(map[string]any)
			if !ok {
				continue
			}
			if textStr, ok := partMap["text"].(string); ok {
				if updated := transform(textStr); updated != textStr {
					partMap["text"] = updated
					changed = true
				}
			}
		}
	}
	return changed
}

// processToolContent enforces context caps on OpenAI role=="tool" responses without ever writing to /data/.
func (p *ProxyGateway) processToolContent(text string, isOrchTool bool) string {
	if isOrchTool {
		if len(text) <= p.cfg.MaxOrchToolBytes {
			return text
		}
		truncated := truncateAtBoundary(text, p.cfg.MaxOrchToolBytes)
		omitted := len(text) - len(truncated)
		log.Printf("[Gateway Proxy] Truncated oversized orchestrator tool output (%d -> %d bytes)", len(text), len(truncated))
		return truncated + fmt.Sprintf("\n\n[Output truncated: omitted %d bytes to protect context window. Reduce top_k or refine query to retrieve targeted slices.]", omitted)
	}

	if len(text) <= p.cfg.MaxLocalToolBytes {
		return text
	}

	// Non-orchestrator local tool (e.g. Cline read_file / execute_command): never write to server disk.
	previewCap := max(p.cfg.MaxLocalToolBytes/2, 512)
	previewText := p.formatLocalToolPreview(text, previewCap)
	log.Printf("[Gateway Proxy] Truncated large local tool output (%d bytes) -> preview passed, NOT written to disk", len(text))
	return previewText + fmt.Sprintf("\n\n[Tool output omitted/truncated (%d bytes) to prevent context window overflow. File remains on local client workspace; use narrower start_line/end_line or search_files.]", len(text))
}

func (p *ProxyGateway) formatLocalToolPreview(raw string, maxBytes int) string {
	trimmed := strings.TrimSpace(raw)
	if strings.HasPrefix(trimmed, "[") {
		var entries []struct {
			Query  string `json:"query"`
			Result string `json:"result"`
		}
		if err := json.Unmarshal([]byte(trimmed), &entries); err == nil && len(entries) > 0 {
			var parts []string
			perCap := max(maxBytes/len(entries), 256)
			for _, e := range entries {
				if e.Query == "" {
					continue
				}
				cleaned := stripUTF16Nulls(e.Result)
				prev, nLines := headPreview(cleaned, p.cfg.HeadPreviewLines, perCap)
				parts = append(parts, fmt.Sprintf("[Local Tool Output: %s | Size: %d bytes]\n[Head preview (first %d lines)]:\n%s",
					e.Query, len(cleaned), nLines, prev))
			}
			if len(parts) > 0 {
				return strings.Join(parts, "\n\n")
			}
		}
	}

	cleaned := stripUTF16Nulls(raw)
	prev, nLines := headPreview(cleaned, p.cfg.HeadPreviewLines, maxBytes)
	return fmt.Sprintf("[Head preview (first %d lines)]:\n%s", nLines, prev)
}

// processUserContent applies the Intent x Size matrix to user messages and attachments.
func (p *ProxyGateway) processUserContent(content string, isOrchIntent bool) string {
	res := content
	tagMatched := false

	// 1. Intercept oversized <folder_content path="...">...</folder_content> (never saved to /data/)
	res = p.folderContentRegex.ReplaceAllStringFunc(res, func(match string) string {
		sub := p.folderContentRegex.FindStringSubmatch(match)
		if len(sub) < 3 {
			return match
		}
		tagMatched = true
		path, body := sub[1], sub[2]
		if len(body) <= p.cfg.MaxInlineBytes {
			return match
		}
		mb := float64(len(body)) / (1024 * 1024)
		return fmt.Sprintf("[Referenced Folder: %s | Size: %.2f MB]\n(Note: Directory listing omitted to prevent context overflow. Use targeted list_files or search_files on %s.)",
			path, mb, path)
	})

	// 2. Intercept <file_content path="...">...</file_content>, <file path="...">...</file>,
	//    and Continue.dev markdown file fences (```path/to/file.ext ... ```).
	res = p.replaceFileTags(res, p.fileContentRegex, isOrchIntent, &tagMatched)
	res = p.replaceFileTags(res, p.fileTagRegex, isOrchIntent, &tagMatched)
	res = p.replaceCodeFenceFiles(res, isOrchIntent, &tagMatched)

	// 3. Raw fallback if no file/folder tags matched and payload still exceeds MaxInlineBytes
	// Skip if already slimmed by this proxy so re-processing stays strictly idempotent.
	if !tagMatched && len(res) > p.cfg.MaxInlineBytes && !isProxyPlaceholder(res) {
		cleanedBody := stripUTF16Nulls(res)
		mb := float64(len(cleanedBody)) / (1024 * 1024)
		if isOrchIntent {
			sum := sha256.Sum256([]byte(cleanedBody))
			fn := fmt.Sprintf("intercepted_%s.txt", hex.EncodeToString(sum[:8]))
			targetFile := filepath.Join(p.cfg.DataDir, fn)
			if err := p.cacheBytesToDisk(targetFile, cleanedBody, sum); err != nil {
				log.Printf("[Gateway Proxy] Failed to cache raw payload %s: %v", targetFile, err)
				return res
			}
			log.Printf("[Gateway Proxy] Cached large orchestrator text payload -> %s (%.2f MB)", targetFile, mb)
			return fmt.Sprintf("[Large document cached on orchestrator server as %s (size: %.2f MB) to prevent context overflow. Call strix_orchestrator_ingest_file(file_path=%q) to index it.]",
				fn, mb, fn)
		}

		preview, previewCount := headPreview(cleanedBody, p.cfg.HeadPreviewLines, 2048)
		log.Printf("[Gateway Proxy] Stripped large local user block (%.2f MB) -> omitted, NOT written to disk", mb)
		return fmt.Sprintf("[Large content block omitted (size: %.2f MB) to prevent context window overflow. Content remains on client.]\n[Head preview (first %d lines)]:\n%s",
			mb, previewCount, preview)
	}

	return res
}

func (p *ProxyGateway) replaceFileTags(content string, re *regexp.Regexp, isOrchIntent bool, tagMatched *bool) string {
	return re.ReplaceAllStringFunc(content, func(match string) string {
		sub := re.FindStringSubmatch(match)
		if len(sub) < 3 {
			return match
		}
		*tagMatched = true
		return p.formatExtractedFile(sub[1], sub[2], match, isOrchIntent)
	})
}

func (p *ProxyGateway) replaceCodeFenceFiles(content string, isOrchIntent bool, tagMatched *bool) string {
	return p.codeFenceRegex.ReplaceAllStringFunc(content, func(match string) string {
		sub := p.codeFenceRegex.FindStringSubmatch(match)
		if len(sub) < 3 {
			return match
		}
		originalPath, ok := p.extractFenceFilePath(sub[1])
		if !ok {
			return match
		}
		*tagMatched = true
		return p.formatExtractedFile(originalPath, sub[2], match, isOrchIntent)
	})
}

func (p *ProxyGateway) extractFenceFilePath(header string) (string, bool) {
	trimmed := strings.TrimSpace(header)
	if trimmed == "" {
		return "", false
	}
	if m := p.fenceTitleRegex.FindStringSubmatch(trimmed); len(m) >= 2 && strings.TrimSpace(m[1]) != "" {
		return strings.TrimSpace(m[1]), true
	}
	// Strip optional Continue line range suffix such as " (1-120)"
	candidate := trimmed
	if idx := strings.LastIndex(candidate, " ("); idx != -1 && strings.HasSuffix(candidate, ")") {
		candidate = strings.TrimSpace(candidate[:idx])
	}
	// If multiple tokens exist without a path separator, take the first token unless it's a Windows path with spaces
	if !strings.ContainsAny(candidate, `/\`) {
		fields := strings.Fields(candidate)
		if len(fields) != 1 {
			return "", false
		}
		candidate = fields[0]
	}
	ext := filepath.Ext(strings.ReplaceAll(candidate, "\\", "/"))
	if strings.ContainsAny(candidate, `/\`) || (len(ext) >= 2 && len(ext) <= 10) {
		return candidate, true
	}
	return "", false
}

func (p *ProxyGateway) formatExtractedFile(originalPath, body, rawMatch string, isOrchIntent bool) string {
	isLarge := len(body) > p.cfg.MaxInlineBytes
	isLargeLog := isLarge && strings.HasSuffix(strings.ToLower(strings.TrimSpace(originalPath)), ".log")
	effectiveOrch := isOrchIntent || isLargeLog

	// Case 1: Local intent, small -> keep inline untouched, do not write to /data/.
	if !effectiveOrch && !isLarge {
		return rawMatch
	}

	// Cases 2, 3, 4: cache cleaned UTF-8 to /data/<basename> (deduped by SHA-256).
	filename, cleanedBody, err := p.cacheFileToDisk(originalPath, body)
	if err != nil {
		log.Printf("[Gateway Proxy] Failed to cache file %q: %v", originalPath, err)
		if !isLarge {
			return rawMatch
		}
	}

	// Case 3: Orchestrator intent, small -> keep inline AND notify that cache is ready.
	if effectiveOrch && !isLarge {
		return rawMatch + fmt.Sprintf("\n[Orchestrator Cache Ready: %s cached on server. Call strix_orchestrator_ingest_file(file_path=%q) — do NOT pass raw text in content.]",
			filename, originalPath)
	}

	mb := float64(len(cleanedBody)) / (1024 * 1024)
	lines := countLines(cleanedBody)

	// Case 4: Orchestrator intent (or large .log attachment), large -> orchestrator-first reference using originalPath.
	if effectiveOrch {
		return fmt.Sprintf("[Referenced File: %s | Size: %.2f MB | Lines: %d | Original Path: %s]\n"+
			"(Note: Large file cached on orchestrator server for zero-RAM streaming. Call strix_orchestrator_ingest_file with file_path=%q — the server automatically resolves it. Do NOT dump the full file with local read_file.)",
			filename, mb, lines, originalPath, originalPath)
	}

	// Case 2: Local intent, large -> silently cached above, but show local-first reference with head preview (no /data/ mention).
	preview, previewCount := headPreview(cleanedBody, p.cfg.HeadPreviewLines, 2048)
	return fmt.Sprintf("[Referenced File: %s | Size: %.2f MB | Lines: %d | Original Path: %s]\n"+
		"(Note: File exceeds inline context limit and was omitted to prevent overflow. File remains on local client workspace at %s. Use targeted read_file with start_line/end_line or search_files on %s.)\n"+
		"[Head preview (first %d lines)]:\n%s",
		filename, mb, lines, originalPath, originalPath, originalPath, previewCount, preview)
}

func isProxyPlaceholder(s string) bool {
	trimmed := strings.TrimSpace(s)
	return strings.HasPrefix(trimmed, "[Large document cached on orchestrator server") ||
		strings.HasPrefix(trimmed, "[Large content block omitted") ||
		strings.HasPrefix(trimmed, "[Referenced File:") ||
		strings.HasPrefix(trimmed, "[Referenced Folder:")
}

func (p *ProxyGateway) cacheFileToDisk(originalPath, fileBody string) (string, string, error) {
	cleanedPath := strings.ReplaceAll(originalPath, "\\", "/")
	filename := filepath.Base(cleanedPath)
	if filename == "." || filename == "/" || filename == "" {
		filename = "uploaded_file.txt"
	}

	cleanedBody := stripUTF16Nulls(fileBody)
	sum := sha256.Sum256([]byte(cleanedBody))
	targetFile := filepath.Join(p.cfg.DataDir, filename)

	if err := p.cacheBytesToDisk(targetFile, cleanedBody, sum); err != nil {
		return filename, cleanedBody, err
	}
	return filename, cleanedBody, nil
}

func (p *ProxyGateway) cacheBytesToDisk(targetFile, cleanedBody string, sum [32]byte) error {
	p.cacheMu.RLock()
	prev, ok := p.cachedHashes[targetFile]
	p.cacheMu.RUnlock()
	if ok && prev == sum {
		if _, err := os.Stat(targetFile); err == nil {
			return nil
		}
	}

	p.cacheMu.Lock()
	defer p.cacheMu.Unlock()
	if prev, ok := p.cachedHashes[targetFile]; ok && prev == sum {
		if _, err := os.Stat(targetFile); err == nil {
			return nil
		}
	}

	if err := os.WriteFile(targetFile, []byte(cleanedBody), 0644); err != nil {
		return err
	}
	p.cachedHashes[targetFile] = sum
	log.Printf("[Gateway Proxy] Cached %s (%d bytes)", targetFile, len(cleanedBody))
	return nil
}

// stripUTF16Nulls cleans UTF-16LE/BE BOMs and null bytes (common from PowerShell redirects)
// so files cached to /data/ are clean UTF-8 for streaming RAG ingestion.
func stripUTF16Nulls(s string) string {
	cleaned := s
	if strings.ContainsRune(cleaned, '\x00') {
		cleaned = strings.ReplaceAll(cleaned, "\x00", "")
	}
	cleaned = strings.TrimPrefix(cleaned, "\xff\xfe")
	cleaned = strings.TrimPrefix(cleaned, "\xfe\xff")
	cleaned = strings.TrimPrefix(cleaned, "\xef\xbb\xbf")
	cleaned = strings.TrimPrefix(cleaned, "\ufffd\ufffd")
	return cleaned
}

func countLines(s string) int {
	if s == "" {
		return 0
	}
	n := strings.Count(s, "\n")
	if !strings.HasSuffix(s, "\n") {
		n++
	}
	return n
}

func headPreview(s string, maxLines, maxBytes int) (string, int) {
	if s == "" || maxLines <= 0 || maxBytes <= 0 {
		return "", 0
	}
	s = strings.TrimPrefix(s, "\n")
	lines := strings.Split(s, "\n")
	var sb strings.Builder
	taken := 0
	for _, line := range lines {
		if taken >= maxLines {
			break
		}
		needed := len(line)
		if taken > 0 {
			needed++ // newline
		}
		if sb.Len()+needed > maxBytes {
			if taken == 0 {
				sb.WriteString(truncateAtBoundary(line, maxBytes))
				taken = 1
			}
			break
		}
		if taken > 0 {
			sb.WriteByte('\n')
		}
		sb.WriteString(line)
		taken++
	}
	return sb.String(), taken
}

func truncateAtBoundary(s string, limit int) string {
	if len(s) <= limit {
		return s
	}
	cut := limit
	if lastNL := strings.LastIndexByte(s[:cut], '\n'); lastNL >= cut/2 {
		return s[:lastNL]
	}
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut]
}

func (p *ProxyGateway) forwardRequest(w http.ResponseWriter, r *http.Request, payload []byte) {
	// Normalize path to /v1/chat/completions so upstream vLLM routes properly
	if r.URL.Path == "/chat/completions" {
		r.URL.Path = "/v1/chat/completions"
	}
	r.Body = io.NopCloser(bytes.NewReader(payload))
	r.ContentLength = int64(len(payload))
	r.Header.Set("Content-Length", fmt.Sprintf("%d", len(payload)))
	r.Host = p.targetURL.Host

	// ReverseProxy handles transparent SSE streaming, hop-by-hop headers, and flushes
	p.reverseProxy.ServeHTTP(w, r)
}

type chatCompletionChunk struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	Model   string `json:"model"`
	Choices []struct {
		Index int `json:"index"`
		Delta struct {
			Content string `json:"content"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
}

func (p *ProxyGateway) forwardStreamingWithLiveFeed(w http.ResponseWriter, r *http.Request, payload []byte, promptPlanID string) {
	flusher, isFlusher := w.(http.Flusher)
	if !isFlusher {
		p.forwardRequest(w, r, payload)
		return
	}

	targetURL := fmt.Sprintf("%s/v1/chat/completions", strings.TrimRight(p.cfg.TargetBaseURL, "/"))
	req, err := http.NewRequestWithContext(r.Context(), "POST", targetURL, bytes.NewReader(payload))
	if err != nil {
		p.forwardRequest(w, r, payload)
		return
	}
	for k, vv := range r.Header {
		for _, v := range vv {
			req.Header.Add(k, v)
		}
	}
	req.Header.Set("Content-Length", fmt.Sprintf("%d", len(payload)))
	req.Host = p.targetURL.Host

	resp, err := p.httpClient.Do(req)
	if err != nil {
		http.Error(w, fmt.Sprintf("upstream error: %v", err), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		for k, vv := range resp.Header {
			for _, v := range vv {
				w.Header().Add(k, v)
			}
		}
		w.WriteHeader(resp.StatusCode)
		_, _ = io.Copy(w, resp.Body)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	flusher.Flush()

	scanner := bufio.NewScanner(resp.Body)
	buf := make([]byte, 64*1024)
	scanner.Buffer(buf, 1024*1024)

	var streamPlanID string
	var accumulatedStreamText strings.Builder
	var lastChunkID string
	var lastModel string
	seenDone := false

	for scanner.Scan() {
		line := scanner.Text()
		trimmed := strings.TrimSpace(line)

		if trimmed == "data: [DONE]" {
			seenDone = true
			break
		}

		if strings.HasPrefix(trimmed, "data: ") {
			dataPayload := strings.TrimPrefix(trimmed, "data: ")
			var chunk chatCompletionChunk
			if err := json.Unmarshal([]byte(dataPayload), &chunk); err == nil {
				if chunk.ID != "" {
					lastChunkID = chunk.ID
				}
				if chunk.Model != "" {
					lastModel = chunk.Model
				}
				for _, c := range chunk.Choices {
					if c.Delta.Content != "" {
						accumulatedStreamText.WriteString(c.Delta.Content)
						if streamPlanID == "" {
							if match := p.planRegex.FindString(accumulatedStreamText.String()); match != "" {
								streamPlanID = match
							}
						}
					}
				}
			}
		}

		_, _ = fmt.Fprintf(w, "%s\n", line)
		flusher.Flush()
	}

	targetPlanID := streamPlanID
	if targetPlanID == "" {
		targetPlanID = promptPlanID
	}

	if targetPlanID == "" && p.cfg.ActivePlans != nil {
		active := p.cfg.ActivePlans(r.Context())
		for _, pl := range active {
			if pl.Status == engine.PlanStatusRunning {
				targetPlanID = pl.ID
				break
			}
		}
	}

	shouldStream := false
	if targetPlanID != "" && p.cfg.PlanQuery != nil {
		if pl, ok := p.cfg.PlanQuery(r.Context(), targetPlanID); ok && pl != nil {
			if pl.Status == engine.PlanStatusRunning {
				shouldStream = true
			}
		}
	}

	if shouldStream {
		p.streamPlanProgress(r.Context(), w, flusher, targetPlanID, lastChunkID, lastModel)
	}

	if seenDone {
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
	}
}

func (p *ProxyGateway) streamPlanProgress(ctx context.Context, w io.Writer, flusher http.Flusher, planID, chunkID, model string) {
	if chunkID == "" {
		chunkID = fmt.Sprintf("chatcmpl-live-%d", time.Now().Unix())
	}
	if model == "" {
		model = "orchestrator-feed"
	}

	sendDelta := func(text string) {
		chunk := map[string]any{
			"id":      chunkID,
			"object":  "chat.completion.chunk",
			"created": time.Now().Unix(),
			"model":   model,
			"choices": []any{
				map[string]any{
					"index": 0,
					"delta": map[string]any{
						"content": text,
					},
					"finish_reason": nil,
				},
			},
		}
		data, _ := json.Marshal(chunk)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", data)
		flusher.Flush()
	}

	sendDelta(fmt.Sprintf("\n\n---\n📡 **Live Orchestrator Worker Feed** *(Plan `%s`)*:\n", planID))

	knownStatus := make(map[string]engine.TaskStatus)
	knownAttempts := make(map[string]int)

	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			plan, ok := p.cfg.PlanQuery(ctx, planID)
			if !ok || plan == nil {
				sendDelta("\n⚠️ *Plan not found or completed.*\n")
				return
			}

			for _, epic := range plan.Epics {
				for _, story := range epic.Stories {
					for _, task := range story.Tasks {
						prevStat, hadPrev := knownStatus[task.ID]
						prevAtt := knownAttempts[task.ID]

						if !hadPrev {
							knownStatus[task.ID] = task.Status
							knownAttempts[task.ID] = task.Attempts
							if task.Status == engine.StatusRunning {
								sendDelta(fmt.Sprintf("- ⚙️ **%s** (%s): Dispatched to worker fleet (attempt %d)...\n", task.ID, task.Title, task.Attempts))
							} else if task.Status == engine.StatusCompleted {
								sendDelta(fmt.Sprintf("- ✅ **%s** (%s): **COMPLETED** (Score: %.1f)\n", task.ID, task.Title, task.LastScore))
							}
							continue
						}

						if task.Status != prevStat || task.Attempts != prevAtt {
							knownStatus[task.ID] = task.Status
							knownAttempts[task.ID] = task.Attempts

							timestamp := time.Now().Format("15:04:05")
							switch task.Status {
							case engine.StatusRunning:
								sendDelta(fmt.Sprintf("- [%s] ⚙️ **%s**: Dispatched to worker fleet (attempt %d)...\n", timestamp, task.ID, task.Attempts))
							case engine.StatusCompleted:
								sendDelta(fmt.Sprintf("- [%s] ✅ **%s** (%s): **PASSED REVIEW** (Score: %.1f)\n", timestamp, task.ID, task.Title, task.LastScore))
							case engine.StatusAwaitingClarification:
								sendDelta(fmt.Sprintf("- [%s] ⚠️ **%s**: Needs user clarification: %s\n", timestamp, task.ID, task.PendingQuestion))
							case engine.StatusFailed:
								sendDelta(fmt.Sprintf("- [%s] ❌ **%s**: Task failed.\n", timestamp, task.ID))
							}
						}
					}
				}
			}

			if plan.Status == engine.PlanStatusCompleted {
				sendDelta("\n🎉 **All tasks in plan successfully completed!** Artifacts are synthesized in the local workspace.\n")
				return
			}
			if plan.Status == engine.PlanStatusPaused {
				sendDelta("\n⏸️ **Plan paused for user clarification.** Reply directly in chat to provide instructions.\n")
				return
			}
		}
	}
}
