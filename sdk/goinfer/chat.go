package goinfer

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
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

	if last.Object == model.ObjectChatText {
		last.Object = model.ObjectChatTextFinal
	}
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
	began := time.Now()
	d, hasMedia, err := model.PrepareMediaDocument(d, b.cfg.ChatTemplateKwargs)
	if err != nil {
		return nil, err
	}
	var images [][]byte
	if hasMedia {
		if d, images, err = imageDocument(d); err != nil {
			return nil, err
		}
	}

	req, err := parseRequest(b.withSamplingDefaults(d), b.window)
	if err != nil {
		return nil, err
	}

	prompt, err := b.renderPrompt(d)
	if err != nil {
		return nil, err
	}
	if len(images) > 0 {
		if prompt, req.vl, err = b.imagePrompt(prompt, images); err != nil {
			return nil, err
		}
	}

	ids, err := b.tok.Encode(prompt, b.addBOS)
	if err != nil {
		return nil, fmt.Errorf("goinfer: tokenize prompt: %w", err)
	}
	if req.vl != nil {
		if err := req.vl.place(ids); err != nil {
			return nil, err
		}
	}
	if len(ids) >= b.window {
		return nil, fmt.Errorf("goinfer: the prompt is %d tokens, the context window %d", len(ids), b.window)
	}

	// The prompt and the reply share the context window.
	req.maxTokens = min(req.maxTokens, b.window-len(ids))
	req.sampling.StopIDs = b.stopIDs

	// A non-streaming response always carries usage; a stream only when
	// stream_options.include_usage asks.
	req.includeUsage = req.includeUsage || !streaming

	id := "chatcmpl-" + uuid.New().String()
	out := model.NewChatOutput(b.parser, d, prompt, id, req.object(), b.responseModelID(), streaming)

	// On a GPU, goinfer reuses what the previous turn left in its KV; the
	// scope tells it where this turn's successor will part from the prompt.
	// (On the CPU a Session finds its own shared prefix.)
	if b.session == nil {
		ctx = decoder.WithKVScope(ctx, b.kvScope(d, ids, req.vl))
	}
	req.prepared = time.Since(began)

	ch := make(chan model.ChatResponse, streamBuffer)
	go b.generate(ctx, req, out, id, ids, ch)

	return ch, nil
}

// generate decodes the reply to prompt and sends it as out shapes it: the
// family's parser splits reasoning, answer and tool calls.
func (b *Backend) generate(ctx context.Context, req request, out *model.ChatOutput, id string, prompt []int, ch chan<- model.ChatResponse) {
	defer close(ch)

	modelID := b.responseModelID()
	object := req.object()

	send := func(resps ...model.ChatResponse) bool {
		for _, resp := range resps {
			select {
			case ch <- resp:
			case <-ctx.Done():
				return false
			}
		}
		return true
	}

	fail := func(err error, u model.Usage) {
		b.observeFailed(ctx, err, "generate")
		select {
		case ch <- model.ChatResponseErr(id, object, modelID, 0, err, u):
		default:
		}
	}

	asked := time.Now()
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
	var (
		tokens <-chan int
		gen    *decoder.Generation
	)
	switch {
	case req.vl != nil:
		v := req.vl
		vlGenerate := b.mdl.GenerateQwenVLDeepstackSpans
		if b.spec != nil { // GOINFER_MTP: the head drafts an image turn's decode too, when the turn runs on the GPU
			vlGenerate = b.spec.GenerateQwenVLDeepstackSpans
		}
		tokens, gen = vlGenerate(genCtx, prompt, v.spans, v.features, v.grids, v.merge, v.imageToken, req.maxTokens, req.sampling)
	default:
		tokens, gen = b.speculate(genCtx, prompt, req)
		if tokens == nil {
			tokens, gen = generate(genCtx, prompt, req.maxTokens, req.sampling)
		}
	}

	stream := b.tok.NewStream()
	stops := newStopMatcher(req.stops)

	var (
		generated  int
		firstToken time.Duration
		stopped    bool
		ids        []int // the tokens generated, for an image turn's parting line
	)

	emit := func(text string) bool {
		if text == "" {
			return true
		}
		return send(out.Write(text)...)
	}

	for tok := range tokens {
		if generated == 0 {
			firstToken = time.Since(start)
			b.observePrefill(ctx, id, len(prompt), firstToken)
		}
		generated++
		if req.vl != nil {
			ids = append(ids, tok)
		}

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
	usage.PromptTokensDetails.CachedTokens = gen.PrefillReused
	if req.vl == nil {
		fmt.Fprintln(os.Stderr, textTurnLine(len(prompt), req.prepared, start.Sub(asked), gen, firstToken, generated))
	} else {
		logImageTurn(len(prompt), len(req.vl.spans), gen, firstToken, generated)
		if line := imageParting(b.lastImageTurn, prompt, gen.PrefillReused, gen.PrefillMatch); line != "" {
			fmt.Fprintln(os.Stderr, line)
		}
		b.lastImageTurn = append(slices.Clone(prompt), ids...)
	}

	err := gen.Err()
	if stopped && errors.Is(err, context.Canceled) && ctx.Err() == nil {
		err = nil // our own cancel, after a stop string
	}
	if err != nil {
		fail(fmt.Errorf("goinfer: generate: %w", err), usage)
		return
	}

	// "" is a natural end: stop, or tool_calls when the model called tools.
	var finish string
	switch {
	case stopped:
		finish = model.FinishReasonStop
	case generated >= req.maxTokens:
		finish = model.FinishReasonLength
	}

	final, err := out.Finish(ctx, b.cfg.Log, finish, req.includeUsage, usage)
	if err == nil {
		b.observeDone(ctx, turn{id: id, promptTokens: len(prompt), reused: gen.PrefillReused, outputTokens: generated,
			tokensPerSecond: usage.TokensPerSecond, waited: start.Sub(asked), ttft: firstToken, total: time.Since(asked)})
	}
	if !send(final...) {
		return
	}
	if err != nil {
		fail(err, usage)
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

	// Thinking is resolved as the llama.cpp backend resolves it: the request
	// (or its chat_template_kwargs), else the model's configured default, else
	// on. The template reads a real bool.
	r["enable_thinking"] = b.thinking(r)
	if _, ok := r["reasoning_effort"]; !ok && b.cfg.DefaultParams.ReasoningEffort != "" {
		r["reasoning_effort"] = b.cfg.DefaultParams.ReasoningEffort
	}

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

// withSamplingDefaults is d with the model's configured sampling defaults
// (model_config.yaml's sampling-parameters, Config.DefaultParams) filled in
// for every key the request leaves out, as the llama.cpp backend applies them.
// A zero in the config means unset, so kronk's own default stands. The request
// map is not modified.
func (b *Backend) withSamplingDefaults(d model.D) model.D {
	dp := b.cfg.DefaultParams
	defaults := []struct {
		key string
		val any
		set bool
	}{
		{"temperature", dp.Temperature, dp.Temperature != 0},
		{"top_k", dp.TopK, dp.TopK != 0},
		{"top_p", dp.TopP, dp.TopP != 0},
		{"min_p", dp.MinP, dp.MinP != 0},
		{"repeat_penalty", dp.RepeatPenalty, dp.RepeatPenalty != 0},
		{"repeat_last_n", dp.RepeatLastN, dp.RepeatLastN != 0},
		{"presence_penalty", dp.PresencePenalty, dp.PresencePenalty != 0},
		{"frequency_penalty", dp.FrequencyPenalty, dp.FrequencyPenalty != 0},
	}
	out, cloned := d, false
	for _, f := range defaults {
		if _, ok := d[f.key]; ok || !f.set {
			continue
		}
		if !cloned {
			out, cloned = maps.Clone(d), true
		}
		out[f.key] = f.val
	}
	return out
}

// thinking reports whether the reply may reason first.
func (b *Backend) thinking(d model.D) bool {
	switch v := d["enable_thinking"].(type) {
	case bool:
		return v
	case string:
		return v == model.ThinkingEnabled
	}
	if t := b.cfg.DefaultParams.Thinking; t != "" {
		return t == model.ThinkingEnabled
	}
	return model.DefEnableThinking == model.ThinkingEnabled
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

// imagePartingMin is how far an image turn's reuse may fall short of the rows its prompt has in common with the slot before
// imageParting reports it: a turn that resumes from its checkpoint falls short by the checkpoint's distance from the last
// prompt's end, a few rows.
const imagePartingMin = 64

// imageParting is the line for an image turn that reused far fewer rows than its prompt has in common with goinfer's slot, ""
// for any other turn: where the prompt parts from the previous image turn's prompt and output as kronk sent and streamed them,
// and the token ids either side, from each. A parting at goinfer's match means the request changed there; a later one means
// the slot's record differs from what kronk sent. Ids, not text, so no conversation reaches the log.
func imageParting(prev, prompt []int, reused, match int) string {
	if len(prev) == 0 || match-reused < imagePartingMin {
		return ""
	}
	k := commonPrefix(prev, prompt)
	around := func(ids []int) []int { return ids[max(k-12, 0):min(k+12, len(ids))] }
	return fmt.Sprintf("goinfer image turn parting: reused %d of %d rows in common with the slot; against the previous image turn (%d rows) this prompt (%d rows) parts at %d; previous %v; this prompt %v",
		reused, match, len(prev), len(prompt), k, around(prev), around(prompt))
}

// textTurnLine is one line per text turn, for where the time before its first
// token goes: kronk's own preparation (rendering, tokenizing, the KV scope),
// the wait for the model, and the copies goinfer times on the Generation (a
// host snapshot restored, a recurrent checkpoint restored and saved). What the
// first token took beyond those is the prefill of the rows not reused and the
// drafter catching up.
func textTurnLine(rows int, prepared, waited time.Duration, gen *decoder.Generation, firstToken time.Duration, generated int) string {
	ms := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }
	line := fmt.Sprintf("goinfer text turn: %d rows, reused %d (slot held %d rows, %d in common; snapshot %d rows in %.0f ms; checkpoint at %d in %.0f ms; saved %v in %.0f ms); prepared %.0f ms, waited %.0f ms; first token %.2f s, %d tokens",
		rows, gen.PrefillReused, gen.PrefillSlot, gen.PrefillMatch, gen.KVSnapRestored, ms(gen.KVSnapRestore), gen.CheckpointRestored,
		ms(gen.CheckpointRestore), gen.CheckpointSaved, ms(gen.CheckpointSave), ms(prepared), ms(waited), firstToken.Seconds(), generated)
	if gen.CheckpointDeclined != "" {
		line += "; checkpoint declined: " + gen.CheckpointDeclined
	}
	if st := gen.Spec; st != nil {
		line += fmt.Sprintf("; drafted: %d of %d accepted in %d rounds", st.Accepted, st.Drafted, st.Rounds)
	}
	return line
}

// logImageTurn writes one line per image turn beside goinfer's own on
// stderr: whether the turn ran on the resident GPU or fell back to the CPU,
// and why, and what it reused. A fallback costs minutes on a large model, and
// goinfer reports its reason only on the Generation.
func logImageTurn(rows, images int, gen *decoder.Generation, firstToken time.Duration, generated int) {
	path := "resident"
	if !gen.ImgPrefillResident {
		path = "CPU"
	}
	why := ""
	if gen.ImgPrefillDecline != "" {
		why = "; declined: " + gen.ImgPrefillDecline
	}
	if gen.CheckpointDeclined != "" {
		why += "; checkpoint declined: " + gen.CheckpointDeclined
	}
	if st := gen.Spec; st != nil {
		why += fmt.Sprintf("; drafted: %d of %d accepted in %d rounds", st.Accepted, st.Drafted, st.Rounds)
	}
	fmt.Fprintf(os.Stderr, "goinfer image turn: %d rows, %d image(s), %s, reused %d (checkpoint at %d, saved %v; slot held %d rows, %d in common); first token %.1f s, %d tokens%s\n",
		rows, images, path, gen.PrefillReused, gen.CheckpointRestored, gen.CheckpointSaved, gen.PrefillSlot, gen.PrefillMatch, firstToken.Seconds(), generated, why)
}
