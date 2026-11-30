package model

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/ardanlabs/kronk/sdk/kronk/applog"
)

// SelectParser returns the output parser for a model: the first custom parser
// (RegisterParser) that claims fp, else the built-in one for its family. A
// backend that generates its own tokens hands it to NewChatOutput.
func SelectParser(fp Fingerprint) Parser {
	return selectParser(fp)
}

// PrepareTextDocument readies a text chat request for a model's chat
// template the way the llama.cpp backend readies it: the model's
// chat_template_kwargs defaults merged under the request's, the request
// validated, tool_choice applied to its tools, array-form text content
// flattened, and assistant tool-call arguments decoded so a template can
// iterate them. It returns a copy and leaves d unchanged. Thinking and
// reasoning effort are left for the caller to resolve.
func PrepareTextDocument(d D, kwargsDefaults D) (D, error) {
	d = d.Clone()
	if err := normalizeChatTemplateKwargs(d, kwargsDefaults); err != nil {
		return nil, err
	}
	if err := ValidateChatRequest(d); err != nil {
		return nil, err
	}
	applyToolChoice(d)

	return deserializeToolCallArguments((*Model)(nil).prepareTextContext(d)), nil
}

// PrepareMediaDocument is PrepareTextDocument for a request that may carry
// media. A message whose content holds image_url, video_url or input_audio
// parts, or a raw or base64 media payload, keeps its media as the llama.cpp
// backend normalizes it: its content is a string, the media's bytes, or a []any
// of strings and []byte in order. hasMedia reports whether any message carries
// media; without media the document is PrepareTextDocument's. It returns a copy
// and leaves d unchanged.
func PrepareMediaDocument(d D, kwargsDefaults D) (doc D, hasMedia bool, err error) {
	mediaType, isOpenAIFormat, msgs, err := detectMediaContent(d)
	if err != nil {
		return nil, false, err
	}
	if mediaType == MediaTypeNone {
		doc, err := PrepareTextDocument(d, kwargsDefaults)
		return doc, false, err
	}

	d = d.Clone()
	if err := normalizeChatTemplateKwargs(d, kwargsDefaults); err != nil {
		return nil, false, err
	}
	if err := ValidateChatRequest(d); err != nil {
		return nil, false, err
	}
	applyToolChoice(d)

	switch {
	case isOpenAIFormat:
		if d, err = toMediaMessage(d, msgs); err != nil {
			return nil, false, err
		}
	default:
		d = convertPlainBase64ToBytes(d)
	}

	return deserializeToolCallArguments(d), true, nil
}

// ChatOutput turns the text a backend decodes for one chat request into the
// responses the llama.cpp engine would send for it. The model family's parser
// splits reasoning, answer and tool-call output; tool calls are parsed and
// checked at the end, and a truncated or invalid one is answered as the
// engine answers it.
//
// Write takes each decoded piece in order and returns the responses to stream
// for it; Finish returns the closing responses. A ChatOutput serves one
// request and is not safe for concurrent use.
type ChatOutput struct {
	parser   Parser
	state    StateMachine
	tools    []D
	suppress bool // tool_choice "none": tool output is answer text

	id, object, modelID string
	streaming           bool

	content, reasoning, tooling strings.Builder

	reasonFlag, completionFlag, toolFlag int
	reasonTokens, completionTokens       int
}

// NewChatOutput starts the output of request d, whose rendered prompt is
// prompt. id, object and modelID label the responses. A nil parser treats
// every piece as answer text.
func NewChatOutput(parser Parser, d D, prompt, id, object, modelID string, streaming bool) *ChatOutput {
	o := ChatOutput{
		parser:    parser,
		id:        id,
		object:    object,
		modelID:   modelID,
		streaming: streaming,
		suppress:  d["tool_choice"] == "none",
	}
	o.tools, _ = d["tools"].([]D)

	if parser == nil {
		return &o
	}

	o.state = parser.NewStateMachine()
	o.state.Reset()
	if sm, ok := o.state.(ToolAwareStateMachine); ok {
		sm.SetTools(o.tools)
	}

	// A prompt that ends by opening a reasoning block has the model already
	// reasoning: prime the parser as the engine does (startSlot).
	trimmed := strings.TrimRight(prompt, " \t\r\n")
	for _, marker := range []string{"<think>", "<|open|>think<|sep|>"} {
		if strings.HasSuffix(trimmed, marker) {
			o.state.Classify(marker)
			o.reasonFlag = 1
			break
		}
	}

	return &o
}

// Write classifies one decoded piece of output, normally one token's text,
// and returns the responses to stream for it: none unless streaming.
func (o *ChatOutput) Write(piece string) []ChatResponse {
	if o.state == nil {
		o.account()
		return o.retain(Result{Channel: ChannelAnswer, Content: piece})
	}

	result, _ := o.state.Classify(piece)
	if o.suppress && result.Channel == ChannelTool {
		result.Channel = ChannelAnswer
	}
	o.updateChannel(result.Channel)
	o.account()

	var out []ChatResponse
	if streamer, ok := o.state.(ToolCallDeltaStreamer); ok && !o.suppress {
		for _, delta := range streamer.ToolCallDeltas() {
			if o.streaming {
				out = append(out, chatResponseToolCallDelta(o.id, o.object, o.modelID, 0, delta))
			}
		}
	}

	if result.Channel == ChannelNone {
		return out
	}

	return append(out, o.retain(result)...)
}

// OutputTokens is the number of pieces written, and of those, the number
// written while the model was reasoning.
func (o *ChatOutput) OutputTokens() (total, reasoning int) {
	return o.reasonTokens + o.completionTokens, o.reasonTokens
}

// Finish ends the output and returns the closing responses: completed tool
// calls for a streaming client, then the final response, then, when
// includeUsage and streaming, the usage response. finishReason is "" for a
// natural end (stop, or tool_calls when the model called tools),
// FinishReasonStop for a request stop string, or FinishReasonLength. An
// invalid tool call that can't be recovered is returned as the error.
func (o *ChatOutput) Finish(ctx context.Context, log applog.Logger, finishReason string, includeUsage bool, usage Usage) ([]ChatResponse, error) {
	var out []ChatResponse

	if flusher, ok := o.state.(StateMachineFlusher); ok {
		for result := flusher.Flush(); result != (Result{}); result = flusher.Flush() {
			if result.Content == "" {
				continue
			}
			if o.suppress && result.Channel == ChannelTool {
				result.Channel = ChannelAnswer
			}
			o.updateChannel(result.Channel)
			out = append(out, o.retain(result)...)
		}
	}

	if log == nil {
		log = func(context.Context, string, ...any) {}
	}

	requestStop := finishReason == FinishReasonStop

	var calls []ResponseToolCall
	var toolErr error
	if buf := strings.TrimSuffix(o.tooling.String(), "\n"); buf != "" {
		if text, replaced := retainLengthTerminatedToolOutput(finishReason, &o.content, &calls); replaced {
			if o.streaming {
				out = append(out, chatResponseDelta(o.id, o.object, o.modelID, 0, text, false, nil))
			}
		} else {
			calls, toolErr = o.parseToolCalls(ctx, log, buf)
		}
	}

	var started []ResponseToolCallDelta
	if streamer, ok := o.state.(ToolCallDeltaStreamer); ok && o.streaming {
		started = streamer.StartedToolCalls()
	}

	switch {
	case toolErr != nil && requestStop:
		valid := calls[:0]
		for _, call := range calls {
			if call.Status == 0 {
				valid = append(valid, call)
			}
		}
		calls, toolErr = valid, nil

	case toolErr != nil:
		text, recovered := recoverInvalidToolCallOutput(o.streaming, started, &o.content, &calls)
		if recovered {
			toolErr = nil
			if o.streaming && text != "" {
				out = append(out, chatResponseDelta(o.id, o.object, o.modelID, 0, text, false, nil))
			}
		}
	}

	if toolErr != nil && finishReason != FinishReasonLength {
		return out, toolErr
	}

	usage.CompletionTokensDetails.ReasoningTokens = o.reasonTokens

	if o.streaming {
		for _, delta := range reconcileStartedToolCalls(calls, started) {
			out = append(out, chatResponseToolCallDelta(o.id, o.object, o.modelID, 0, delta))
		}
	}

	final := chatResponseFinal(o.id, o.object, o.modelID, 0, o.content.String(), o.reasoning.String(), calls, nil,
		finishReason, includeUsage && !o.streaming, usage)
	out = append(out, final)

	if o.streaming && includeUsage {
		out = append(out, chatResponseUsage(final, usage))
	}

	return out, nil
}

// parseToolCalls parses the buffered tool-call output and checks each call,
// returning the first invalid one as the error.
func (o *ChatOutput) parseToolCalls(ctx context.Context, log applog.Logger, buf string) ([]ResponseToolCall, error) {
	var calls []ResponseToolCall
	if parser, ok := o.parser.(ToolCallSchemaParser); ok {
		calls = parser.ToolCallWithSchema(ctx, log, buf, o.tools)
	} else {
		calls = o.parser.ToolCall(ctx, log, buf)
	}

	var first error
	for i, call := range calls {
		if call.Status != 0 {
			log(ctx, "tool-call", "status", "parse-error", "index", i, "func", call.Function.Name, "error", call.Error)
			if first == nil {
				first = fmt.Errorf("model emitted an invalid tool call at index %d: %s", i, call.Error)
			}
			continue
		}
		if _, err := json.Marshal(map[string]any(call.Function.Arguments)); err != nil {
			calls[i].Status, calls[i].Error = 2, err.Error()
			if first == nil {
				first = fmt.Errorf("model emitted invalid tool call arguments at index %d: %w", i, err)
			}
		}
	}

	return calls, first
}

// retain keeps a classified result and returns its delta when streaming. A
// newline that only opens a reasoning block or an answer is dropped, as the
// engine drops it (Model.isUnnecessaryCRLF).
func (o *ChatOutput) retain(result Result) []ChatResponse {
	if result.Channel != ChannelTool {
		if o.reasonFlag == 1 && result.Content == "\n" || o.completionFlag == 1 && (result.Content == "\n" || result.Content == "\n\n") {
			return nil
		}
	}

	switch result.Channel {
	case ChannelReasoning:
		o.reasoning.WriteString(result.Content)
	case ChannelTool:
		o.tooling.WriteString(result.Content)
		return nil
	default:
		o.content.WriteString(result.Content)
	}

	if !o.streaming || result.Content == "" {
		return nil
	}

	return []ChatResponse{chatResponseDelta(o.id, o.object, o.modelID, 0, result.Content, result.Channel == ChannelReasoning, nil)}
}

func (o *ChatOutput) updateChannel(channel Channel) {
	switch channel {
	case ChannelReasoning:
		o.reasonFlag++
		o.completionFlag, o.toolFlag = 0, 0
	case ChannelAnswer:
		o.completionFlag++
		o.reasonFlag, o.toolFlag = 0, 0
	case ChannelTool:
		o.toolFlag++
		o.reasonFlag, o.completionFlag = 0, 0
	}
}

func (o *ChatOutput) account() {
	if o.reasonFlag > 0 {
		o.reasonTokens++
	} else {
		o.completionTokens++
	}
}
