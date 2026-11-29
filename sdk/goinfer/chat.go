package goinfer

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"strings"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/google/uuid"
	"github.com/townsendmerino/goinfer/decoder"
)

const streamBuffer = 32

// Chat runs a chat request and returns the final response.
func (b *Backend) Chat(ctx context.Context, d model.D) (model.ChatResponse, error) {
	if err := model.ValidateChatRequest(d); err != nil {
		return model.ChatResponse{}, err
	}

	ch, err := b.chat(ctx, d, false)
	if err != nil {
		return model.ChatResponse{}, err
	}

	var last model.ChatResponse
	for resp := range ch {
		last = resp
	}

	if len(last.Choices) > 0 && last.Choices[0].FinishReason() == model.FinishReasonError {
		if err := ctx.Err(); err != nil {
			return last, err
		}
		msg := "unknown error"
		if d := last.Choices[0].Delta; d != nil && d.Content != "" {
			msg = d.Content
		}
		return last, errors.New(msg)
	}

	last.Object = model.ObjectChatTextFinal
	if len(last.Choices) > 0 {
		last.Choices[0].Delta = nil
	}

	return last, nil
}

// ChatStreaming runs a chat request, sending a delta per piece of text, then
// the final response, then a usage response when
// stream_options.include_usage is true.
func (b *Backend) ChatStreaming(ctx context.Context, d model.D) (<-chan model.ChatResponse, error) {
	if err := model.ValidateChatRequest(d); err != nil {
		return nil, err
	}

	return b.chat(ctx, d, true)
}

func (b *Backend) chat(ctx context.Context, d model.D, streaming bool) (<-chan model.ChatResponse, error) {
	req, err := parseRequest(d, b.window)
	if err != nil {
		return nil, err
	}

	prompt, err := b.renderPrompt(d)
	if err != nil {
		return nil, err
	}

	ids, err := b.tok.Encode(prompt, b.addBOS)
	if err != nil {
		return nil, fmt.Errorf("goinfer: tokenize prompt: %w", err)
	}
	if len(ids) >= b.window {
		return nil, fmt.Errorf("goinfer: the prompt is %d tokens, the context window %d", len(ids), b.window)
	}

	// The prompt and the reply share the context window.
	req.maxTokens = min(req.maxTokens, b.window-len(ids))
	req.sampling.StopIDs = b.stopIDs

	ch := make(chan model.ChatResponse, streamBuffer)
	go b.generate(ctx, req, ids, streaming, ch)

	return ch, nil
}

func (b *Backend) generate(ctx context.Context, req request, prompt []int, streaming bool, ch chan<- model.ChatResponse) {
	defer close(ch)

	id := "chatcmpl-" + uuid.New().String()
	modelID := b.responseModelID()
	object := model.ObjectChatText

	send := func(resp model.ChatResponse) bool {
		select {
		case ch <- resp:
			return true
		case <-ctx.Done():
			return false
		}
	}

	fail := func(err error, u model.Usage) {
		select {
		case ch <- model.ChatResponseErr(id, object, modelID, 0, err, u):
		default:
		}
	}

	b.mu.Lock()
	defer b.mu.Unlock()

	if b.closed {
		fail(errors.New("goinfer: the model is unloaded"), model.Usage{})
		return
	}

	genCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	start := time.Now()
	// On the CPU a Session reuses the previous turn's KV for a shared prompt
	// prefix. On a GPU, Model.Generate runs on the resident runner, which
	// keeps its KV on the device and reuses the prefix itself; a Session's
	// host-side cache would take the generation off the GPU.
	generate := b.mdl.Generate
	if b.session != nil {
		generate = b.session.Generate
	}
	tokens, gen := b.speculate(genCtx, prompt, req)
	if tokens == nil {
		tokens, gen = generate(genCtx, prompt, req.maxTokens, req.sampling)
	}

	stream := b.tok.NewStream()
	stops := newStopMatcher(req.stops)

	var (
		content    strings.Builder
		generated  int
		firstToken time.Duration
		stopped    bool
	)

	emit := func(text string) bool {
		if text == "" {
			return true
		}
		content.WriteString(text)
		if !streaming {
			return true
		}
		return send(delta(id, object, modelID, text))
	}

	for tok := range tokens {
		if generated == 0 {
			firstToken = time.Since(start)
		}
		generated++

		if stopped {
			continue // drain after a stop string; cancel is on its way
		}

		piece, err := stream.Write(tok)
		if err != nil {
			cancel()
			fail(fmt.Errorf("goinfer: decode token: %w", err), model.Usage{})
			return
		}

		text, hit := stops.Write(piece)
		if !emit(text) {
			cancel()
			return
		}
		if hit != "" {
			stopped = true
			cancel()
		}
	}

	if !stopped {
		text, _ := stops.Write(stream.Flush())
		if !emit(text + stops.Flush()) {
			return
		}
	}

	usage := usageFor(len(prompt), generated, firstToken, time.Since(start))

	err := gen.Err()
	if stopped && errors.Is(err, context.Canceled) && ctx.Err() == nil {
		err = nil // our own cancel, after a stop string
	}
	if err != nil {
		fail(fmt.Errorf("goinfer: generate: %w", err), usage)
		return
	}

	finish := model.FinishReasonStop
	if !stopped && generated >= req.maxTokens {
		finish = model.FinishReasonLength
	}

	final := finalResponse(id, object, modelID, content.String(), finish, !streaming, usage)
	if !send(final) {
		return
	}

	if streaming && req.includeUsage {
		send(model.ChatResponse{
			ID:                final.ID,
			Object:            final.Object,
			Created:           final.Created,
			Model:             final.Model,
			SystemFingerprint: final.SystemFingerprint,
			Choices:           []model.Choice{},
			Usage:             &usage,
		})
	}
}

// speculate runs a request through the MTP head's speculative decoder, whose
// output follows the model's own: token for token when greedy, in
// distribution when sampled. It returns a nil channel when the request isn't
// one it serves (penalties without temperature) or there is no head, and the
// caller decodes as usual.
func (b *Backend) speculate(ctx context.Context, prompt []int, req request) (<-chan int, *decoder.Generation) {
	sp := req.sampling
	if b.spec == nil || sp.LogitProcessor != nil || sp.Temperature <= 0 && sp.HistoryDependent() {
		return nil, nil
	}
	tokens, gen, err := b.spec.GenerateStream(ctx, prompt, req.maxTokens, sp)
	if err != nil {
		return nil, nil
	}
	return tokens, gen
}

// renderPrompt renders the request with the model's chat template, the way
// the llama.cpp backend does for a text-only model.
func (b *Backend) renderPrompt(d model.D) (string, error) {
	r := make(model.D, len(d))
	maps.Copy(r, d)

	if kwargs, ok := r["chat_template_kwargs"].(model.D); ok {
		for key, value := range kwargs {
			if _, exists := r[key]; !exists {
				r[key] = value
			}
		}
	}

	if _, ok := r["add_generation_prompt"]; !ok {
		r["add_generation_prompt"] = true
	}

	// This backend doesn't separate reasoning from the answer, and a request
	// asking for thinking is refused (parseRequest), so a reasoning model's
	// template is always told to answer directly rather than left to its own
	// default, which differs between templates.
	r["enable_thinking"] = false

	// When the tokenizer adds BOS itself, an empty bos_token keeps the
	// template from adding a second one.
	if _, ok := r["bos_token"]; !ok {
		r["bos_token"] = b.bosText
		if b.addBOS {
			r["bos_token"] = ""
		}
	}
	if _, ok := r["eos_token"]; !ok {
		r["eos_token"] = b.eosText
	}

	prompt, err := b.tmpl.Render(r)
	if err != nil {
		return "", fmt.Errorf("goinfer: render chat template: %w", err)
	}

	return prompt, nil
}

func (b *Backend) responseModelID() string {
	if b.cfg.ResponseModelID != "" {
		return b.cfg.ResponseModelID
	}

	return b.info.ID
}

func usageFor(prompt, completion int, firstToken, total time.Duration) model.Usage {
	u := model.Usage{
		PromptTokens:       prompt,
		CompletionTokens:   completion,
		TotalTokens:        prompt + completion,
		TimeToFirstTokenMS: float64(firstToken.Microseconds()) / 1000,
	}

	if decode := total - firstToken; completion > 1 && decode > 0 {
		u.TokensPerSecond = float64(completion-1) / decode.Seconds()
	}

	return u
}

func delta(id, object, modelID, text string) model.ChatResponse {
	return model.ChatResponse{
		ID:                id,
		Object:            object,
		Created:           time.Now().Unix(),
		Model:             modelID,
		SystemFingerprint: "fp_kronk",
		Choices: []model.Choice{{
			Delta: &model.ResponseMessage{Role: model.RoleAssistant, Content: text},
		}},
	}
}

func finalResponse(id, object, modelID, content, finish string, withUsage bool, u model.Usage) model.ChatResponse {
	resp := model.ChatResponse{
		ID:                id,
		Object:            object,
		Created:           time.Now().Unix(),
		Model:             modelID,
		SystemFingerprint: "fp_kronk",
		Choices: []model.Choice{{
			Message:         &model.ResponseMessage{Role: model.RoleAssistant, Content: content},
			Delta:           &model.ResponseMessage{},
			FinishReasonPtr: &finish,
		}},
	}
	if withUsage {
		resp.Usage = &u
	}

	return resp
}

// =============================================================================

// Tokenize counts the tokens of d["input"], wrapped as a user message in the
// chat template when apply_template is true.
func (b *Backend) Tokenize(ctx context.Context, d model.D) (model.TokenizeResponse, error) {
	input, ok := d["input"].(string)
	if !ok {
		return model.TokenizeResponse{}, errors.New("goinfer: tokenize: input is required and must be a string")
	}

	text := input
	if apply, _ := d["apply_template"].(bool); apply {
		r := model.D{"messages": []model.D{{"role": model.RoleUser, "content": input}}}
		if v, ok := d["add_generation_prompt"]; ok {
			r["add_generation_prompt"] = v
		}

		prompt, err := b.renderPrompt(r)
		if err != nil {
			return model.TokenizeResponse{}, err
		}
		text = prompt
	}

	ids, err := b.tok.Encode(text, b.addBOS)
	if err != nil {
		return model.TokenizeResponse{}, fmt.Errorf("goinfer: tokenize: %w", err)
	}

	return model.TokenizeResponse{
		Object:  "tokenize",
		Created: time.Now().Unix(),
		Model:   b.responseModelID(),
		Tokens:  len(ids),
	}, nil
}
