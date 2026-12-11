package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/openaimodel"
	"google.golang.org/genai"
)

// noThinkingRoundTripper injects chat_template_kwargs.enable_thinking=false on
// /chat/completions POST requests so vLLM Gemma 4 does not exhaust max_tokens
// on reasoning traces before emitting structured JSON output.
type noThinkingRoundTripper struct {
	base http.RoundTripper
}

func (rt *noThinkingRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	base := rt.base
	if base == nil {
		base = http.DefaultTransport
	}
	if req.Method != http.MethodPost || !strings.HasSuffix(req.URL.Path, "/chat/completions") || req.Body == nil {
		return base.RoundTrip(req)
	}

	raw, err := io.ReadAll(req.Body)
	_ = req.Body.Close()
	if err != nil {
		return nil, err
	}

	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		cloned := req.Clone(req.Context())
		cloned.Body = io.NopCloser(bytes.NewReader(raw))
		cloned.ContentLength = int64(len(raw))
		return base.RoundTrip(cloned)
	}

	kwargs, ok := body["chat_template_kwargs"].(map[string]any)
	if !ok || kwargs == nil {
		kwargs = make(map[string]any)
	}
	if _, exists := kwargs["enable_thinking"]; !exists {
		kwargs["enable_thinking"] = false
	}
	body["chat_template_kwargs"] = kwargs

	out, err := json.Marshal(body)
	if err != nil {
		cloned := req.Clone(req.Context())
		cloned.Body = io.NopCloser(bytes.NewReader(raw))
		cloned.ContentLength = int64(len(raw))
		return base.RoundTrip(cloned)
	}

	cloned := req.Clone(req.Context())
	cloned.Body = io.NopCloser(bytes.NewReader(out))
	cloned.ContentLength = int64(len(out))
	return base.RoundTrip(cloned)
}

// NewVLLMHTTPClient returns an *http.Client that disables Gemma 4 thinking
// traces on /chat/completions requests for fast, deterministic JSON output.
func NewVLLMHTTPClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout:   timeout,
		Transport: &noThinkingRoundTripper{base: http.DefaultTransport},
	}
}

// adkModelClient adapts any google.golang.org/adk/v2/model.LLM (such as
// openaimodel.NewModel) to the package's LLMClient interface, eliminating
// duplicate OpenAI HTTP transport code.
type adkModelClient struct {
	llm model.LLM
}

// NewADKClient wraps an existing ADK model.LLM as an LLMClient so callers
// (e.g. LRMPersonaEngine and the root ADK agent) share a single model client.
func NewADKClient(m model.LLM) LLMClient {
	return &adkModelClient{llm: m}
}

func newADKHTTPClient(baseURL string, cfg clientConfig) LLMClient {
	base := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if !strings.HasSuffix(base, "/v1") {
		base += "/v1"
	}
	apiKey := cfg.apiKey
	if apiKey == "" {
		// Prevent openai-go from falling back to host OPENAI_API_KEY env var
		// and leaking it to local/custom endpoints.
		apiKey = "local"
	}
	modelName := cfg.model
	if modelName == "" {
		modelName = "default"
	}

	var httpClient *http.Client
	if cfg.httpClient != nil {
		copied := *cfg.httpClient
		copied.Transport = &noThinkingRoundTripper{base: cfg.httpClient.Transport}
		httpClient = &copied
	} else {
		httpClient = NewVLLMHTTPClient(300 * time.Second)
	}

	m, err := openaimodel.NewModel(context.Background(), modelName, &openaimodel.ClientConfig{
		APIKey:     apiKey,
		BaseURL:    base,
		HTTPClient: httpClient,
		API:        openaimodel.APIChatCompletions,
	})
	if err != nil {
		return &errLLMClient{err: fmt.Errorf("init ADK openaimodel for %s: %w", base, err)}
	}
	return &adkModelClient{llm: m}
}

type errLLMClient struct {
	err error
}

func (e *errLLMClient) Complete(context.Context, CompletionRequest) (CompletionResponse, error) {
	return CompletionResponse{}, e.err
}

// Complete executes a non-streaming GenerateContent call through the ADK model.LLM.
func (c *adkModelClient) Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error) {
	var sysParts []*genai.Part
	var contents []*genai.Content

	for _, m := range req.Messages {
		switch m.Role {
		case RoleSystem:
			sysParts = append(sysParts, genai.NewPartFromText(m.Content))
		case RoleAssistant:
			contents = append(contents, genai.NewContentFromText(m.Content, genai.RoleModel))
		default:
			contents = append(contents, genai.NewContentFromText(m.Content, genai.RoleUser))
		}
	}

	temp := float32(req.Temperature)
	genCfg := &genai.GenerateContentConfig{
		Temperature: &temp,
	}
	if len(sysParts) > 0 {
		genCfg.SystemInstruction = &genai.Content{Parts: sysParts}
	}
	if req.MaxTokens > 0 {
		genCfg.MaxOutputTokens = int32(req.MaxTokens)
	}
	if req.JSONMode {
		genCfg.ResponseMIMEType = "application/json"
	}

	llmReq := &model.LLMRequest{
		Model:    req.Model,
		Contents: contents,
		Config:   genCfg,
	}

	start := time.Now()
	var contentBuf strings.Builder
	var lastResp *model.LLMResponse

	for resp, err := range c.llm.GenerateContent(ctx, llmReq, false) {
		if err != nil {
			return CompletionResponse{}, fmt.Errorf("adk model %s (tag %s): %w", c.llm.Name(), req.Tag, err)
		}
		if resp == nil {
			continue
		}
		if resp.ErrorMessage != "" {
			return CompletionResponse{}, fmt.Errorf("adk model %s error (%s): %s", c.llm.Name(), resp.ErrorCode, resp.ErrorMessage)
		}
		lastResp = resp
		if resp.Content != nil {
			for _, p := range resp.Content.Parts {
				if p != nil && p.Text != "" && !p.Thought {
					contentBuf.WriteString(p.Text)
				}
			}
		}
	}

	out := CompletionResponse{
		Content: contentBuf.String(),
		Model:   c.llm.Name(),
		Latency: time.Since(start),
	}
	if lastResp != nil {
		if lastResp.ModelVersion != "" {
			out.Model = lastResp.ModelVersion
		}
		out.FinishReason = string(lastResp.FinishReason)
		if lastResp.UsageMetadata != nil {
			out.Usage = Usage{
				PromptTokens:     int(lastResp.UsageMetadata.PromptTokenCount),
				CompletionTokens: int(lastResp.UsageMetadata.CandidatesTokenCount),
				TotalTokens:      int(lastResp.UsageMetadata.TotalTokenCount),
			}
		}
	}
	return out, nil
}
