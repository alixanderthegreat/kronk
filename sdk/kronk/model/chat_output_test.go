package model

import (
	"strings"
	"testing"
)

// writeAll feeds pieces to o and returns what it streamed.
func writeAll(o *ChatOutput, pieces ...string) []ChatResponse {
	var out []ChatResponse
	for _, p := range pieces {
		out = append(out, o.Write(p)...)
	}
	return out
}

func qwenParser(t *testing.T) Parser {
	t.Helper()
	p := SelectParser(Fingerprint{Architecture: "qwen35"})
	if p == nil || p.Name() != "qwen" {
		t.Fatalf("SelectParser(qwen35) = %v, want the qwen parser", p)
	}
	return p
}

var weatherTools = []D{{"type": "function", "function": D{
	"name":       "get_weather",
	"parameters": D{"type": "object", "properties": D{"city": D{"type": "string"}}},
}}}

func TestChatOutput_reasoningAnswerAndToolCall(t *testing.T) {
	for _, streaming := range []bool{false, true} {
		d := D{"tools": weatherTools}
		o := NewChatOutput(qwenParser(t), d, "<|im_start|>assistant\n<think>\n", "id", ObjectChatText, "m", streaming)

		streamed := writeAll(o, "Paris", " weather", "</think>", "\n\n", "Checking.", "\n",
			"<tool_call>", "\n", `{"name": "get_weather", `, `"arguments": {"city": "Paris"}}`, "\n", "</tool_call>")
		final, err := o.Finish(t.Context(), nil, "", true, Usage{PromptTokens: 5, CompletionTokens: 12, TotalTokens: 17})
		if err != nil {
			t.Fatalf("streaming=%v: finish: %v", streaming, err)
		}

		if !streaming && len(streamed) != 0 {
			t.Errorf("a non-streaming output streamed %d responses", len(streamed))
		}

		var resp ChatResponse
		for _, r := range final {
			if len(r.Choices) > 0 && r.Choices[0].Message != nil {
				resp = r
			}
		}
		msg := resp.Choices[0].Message
		if got := resp.Choices[0].FinishReason(); got != FinishReasonTool {
			t.Errorf("streaming=%v: finish reason %q, want %q", streaming, got, FinishReasonTool)
		}
		if msg.Reasoning != "Paris weather" {
			t.Errorf("streaming=%v: reasoning %q", streaming, msg.Reasoning)
		}
		if strings.TrimSpace(msg.Content) != "Checking." {
			t.Errorf("streaming=%v: content %q", streaming, msg.Content)
		}
		if len(msg.ToolCalls) != 1 || msg.ToolCalls[0].Function.Name != "get_weather" || msg.ToolCalls[0].Function.Arguments["city"] != "Paris" {
			t.Fatalf("streaming=%v: tool calls %+v", streaming, msg.ToolCalls)
		}

		// </think> counts as reasoning, as the engine counts a closing marker.
		if total, reasoning := o.OutputTokens(); total != 12 || reasoning != 4 {
			t.Errorf("streaming=%v: output tokens %d (%d reasoning), want 12 (4)", streaming, total, reasoning)
		}

		if streaming {
			var reasoning, content strings.Builder
			var toolDeltas int
			for _, r := range append(streamed, final...) {
				if len(r.Choices) == 0 || r.Choices[0].Delta == nil {
					continue
				}
				reasoning.WriteString(r.Choices[0].Delta.Reasoning)
				content.WriteString(r.Choices[0].Delta.Content)
				toolDeltas += len(r.Choices[0].Delta.ToolCallDeltas)
			}
			if reasoning.String() != "Paris weather" || strings.TrimSpace(content.String()) != "Checking." {
				t.Errorf("streamed reasoning %q, content %q", reasoning.String(), content.String())
			}
			if toolDeltas == 0 {
				t.Error("no tool-call deltas streamed")
			}
			if last := final[len(final)-1]; last.Usage == nil || len(last.Choices) != 0 {
				t.Error("include_usage didn't end the stream with a usage response")
			}
		}
	}
}

func TestChatOutput_toolChoiceNoneIsText(t *testing.T) {
	o := NewChatOutput(qwenParser(t), D{"tools": weatherTools, "tool_choice": "none"}, "prompt", "id", ObjectChatText, "m", false)
	writeAll(o, "<tool_call>", `{"name": "get_weather", "arguments": {}}`, "</tool_call>")
	final, err := o.Finish(t.Context(), nil, "", false, Usage{})
	if err != nil {
		t.Fatal(err)
	}
	msg := final[len(final)-1].Choices[0].Message
	if len(msg.ToolCalls) != 0 || !strings.Contains(msg.Content, "get_weather") {
		t.Errorf("tool_choice none: content %q, calls %v", msg.Content, msg.ToolCalls)
	}
}

func TestChatOutput_truncatedToolCall(t *testing.T) {
	o := NewChatOutput(qwenParser(t), D{"tools": weatherTools}, "prompt", "id", ObjectChatText, "m", false)
	writeAll(o, "<tool_call>", `{"name": "get_wea`)
	final, err := o.Finish(t.Context(), nil, FinishReasonLength, false, Usage{})
	if err != nil {
		t.Fatal(err)
	}
	msg := final[len(final)-1].Choices[0].Message
	if msg.Content != lengthTerminatedToolMessage || len(msg.ToolCalls) != 0 {
		t.Errorf("a tool call cut off by max_tokens answered %q with calls %v", msg.Content, msg.ToolCalls)
	}
}

func TestChatOutput_noParserIsAnswer(t *testing.T) {
	o := NewChatOutput(nil, D{}, "prompt", "id", ObjectChatText, "m", true)
	streamed := writeAll(o, "Hello", ", world")
	final, err := o.Finish(t.Context(), nil, "", false, Usage{})
	if err != nil {
		t.Fatal(err)
	}
	if len(streamed) != 2 || final[len(final)-1].Choices[0].Message.Content != "Hello, world" {
		t.Errorf("streamed %d, final %+v", len(streamed), final[len(final)-1].Choices[0].Message)
	}
}
