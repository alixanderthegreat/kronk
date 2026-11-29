//go:build goinfer_parity

// The parity suite runs one GGUF model on both backends, llama.cpp through
// yzma and goinfer, and requires the same answers at temperature 0. It needs
// llama.cpp's libraries and a model file, so it runs only when asked:
//
//	KRONK_PARITY_MODEL=/path/model.gguf [KRONK_PARITY_LIBS=/path/libs] \
//	  go test -tags goinfer_parity -run Parity -v .
//
// A model both engines support is required; a small instruct model in Q8_0
// keeps the run short.
package goinfer

import (
	"context"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk"
	"github.com/ardanlabs/kronk/sdk/kronk/model"
)

const parityWindow = 2048

var (
	parityOnce  sync.Once
	parityLlama *kronk.Kronk
	parityGo    *kronk.Kronk
	parityErr   error
)

func parityPair(t *testing.T) (*kronk.Kronk, *kronk.Kronk) {
	t.Helper()

	path := os.Getenv("KRONK_PARITY_MODEL")
	if path == "" {
		t.Skip("KRONK_PARITY_MODEL is not set")
	}

	parityOnce.Do(func() {
		var initOpts []kronk.InitOption
		if libs := os.Getenv("KRONK_PARITY_LIBS"); libs != "" {
			initOpts = append(initOpts, kronk.WithLibPath(libs))
		}
		if parityErr = kronk.Init(initOpts...); parityErr != nil {
			return
		}

		opts := []model.Option{
			model.WithModelFiles([]string{path}),
			model.WithContextWindow(parityWindow),
			model.WithNSeqMax(1),
			// Kronk inverts llama.cpp's convention: -1 is no layers on the
			// GPU (0, the default, is all of them). The reference runs on
			// the CPU so it never competes with goinfer for the device.
			model.WithNGpuLayers(-1),
		}

		ctx := context.Background()
		if parityLlama, parityErr = kronk.NewWithContext(ctx, opts...); parityErr != nil {
			return
		}
		parityGo, parityErr = kronk.NewWithBackend(ctx, Load, opts...)
	})

	if parityErr != nil {
		t.Fatalf("load the pair: %v", parityErr)
	}

	return parityLlama, parityGo
}

func greedy(messages []model.D, extra model.D) model.D {
	d := model.D{
		"messages":    messages,
		"temperature": 0,
		"max_tokens":  48,
		// The goinfer backend always renders a reasoning model's template
		// in non-thinking mode; the llama.cpp backend is asked to match.
		"enable_thinking": false,
	}
	for k, v := range extra {
		d[k] = v
	}

	return d
}

func user(text string) []model.D {
	return []model.D{{"role": "user", "content": text}}
}

func content(t *testing.T, resp model.ChatResponse) (string, string) {
	t.Helper()

	if len(resp.Choices) == 0 || resp.Choices[0].Message == nil {
		t.Fatalf("response has no message: %+v", resp)
	}

	return resp.Choices[0].Message.Content, resp.Choices[0].FinishReason()
}

func TestParity_greedyChat(t *testing.T) {
	llama, gi := parityPair(t)

	cases := map[string][]model.D{
		"fact":       user("What is the capital of France? Answer in one sentence."),
		"arithmetic": user("What is 17 times 23? Reply with the number only."),
		"list":       user("Name three primary colors, comma separated."),
		"system": {
			{"role": "system", "content": "You are a terse assistant. Answer in at most five words."},
			{"role": "user", "content": "Why is the sky blue?"},
		},
		"multi-turn": {
			{"role": "user", "content": "My name is Ada."},
			{"role": "assistant", "content": "Nice to meet you, Ada."},
			{"role": "user", "content": "What is my name?"},
		},
	}

	for name, msgs := range cases {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
			defer cancel()

			want, err := llama.Chat(ctx, greedy(msgs, model.D{"logprobs": true, "top_logprobs": 5}))
			if err != nil {
				t.Fatalf("llama.cpp: %v", err)
			}
			got, err := gi.Chat(ctx, greedy(msgs, nil))
			if err != nil {
				t.Fatalf("goinfer: %v", err)
			}

			wantText, wantFinish := content(t, want)
			gotText, gotFinish := content(t, got)

			t.Logf("llama.cpp: %q (%s, %d prompt tokens)", wantText, wantFinish, want.Usage.PromptTokens)
			t.Logf("goinfer:   %q (%s, %d prompt tokens)", gotText, gotFinish, got.Usage.PromptTokens)

			if got.Usage.PromptTokens != want.Usage.PromptTokens {
				t.Errorf("prompt tokens: llama.cpp %d, goinfer %d", want.Usage.PromptTokens, got.Usage.PromptTokens)
			}

			if gotText == wantText {
				if gotFinish != wantFinish {
					t.Errorf("finish reason: llama.cpp %q, goinfer %q", wantFinish, gotFinish)
				}
				if got.Usage.CompletionTokens != want.Usage.CompletionTokens {
					t.Errorf("completion tokens: llama.cpp %d, goinfer %d", want.Usage.CompletionTokens, got.Usage.CompletionTokens)
				}
				return
			}

			// The engines do their arithmetic differently (llama.cpp
			// multiplies in the quantized format, goinfer in f32), so a
			// greedy choice between two near-equal tokens may go either way.
			// A divergence passes only at such a near-tie.
			if why := nearTie(want, gotText); why != "" {
				t.Errorf("content differs, and not at a near-tie: %s\n llama.cpp %q\n goinfer   %q", why, wantText, gotText)
			} else {
				t.Logf("diverged at a near-tie, allowed")
			}
		})
	}
}

// compareGreedy runs d on both backends and requires the same content, or a
// divergence at a near-tie (see nearTie). It returns both responses and
// whether the content was identical.
func compareGreedy(t *testing.T, llama, gi *kronk.Kronk, d func() model.D) (model.ChatResponse, model.ChatResponse, bool) {
	t.Helper()

	ld := d()
	ld["logprobs"] = true
	ld["top_logprobs"] = 5

	want, err := llama.Chat(t.Context(), ld)
	if err != nil {
		t.Fatalf("llama.cpp: %v", err)
	}
	got, err := gi.Chat(t.Context(), d())
	if err != nil {
		t.Fatalf("goinfer: %v", err)
	}

	wantText, wantFinish := content(t, want)
	gotText, gotFinish := content(t, got)
	t.Logf("llama.cpp %q (%s)", wantText, wantFinish)
	t.Logf("goinfer   %q (%s)", gotText, gotFinish)

	if gotText == wantText {
		if gotFinish != wantFinish {
			t.Errorf("finish reason: llama.cpp %q, goinfer %q", wantFinish, gotFinish)
		}
		return want, got, true
	}

	if why := nearTie(want, gotText); why != "" {
		t.Errorf("content differs, and not at a near-tie: %s", why)
	} else {
		t.Logf("diverged at a near-tie, allowed")
	}

	return want, got, false
}

func TestParity_maxTokens(t *testing.T) {
	llama, gi := parityPair(t)

	d := func() model.D {
		return greedy(user("Count from one to fifty in words, separated by spaces."), model.D{"max_tokens": 8})
	}

	_, got, _ := compareGreedy(t, llama, gi, d)

	if _, finish := content(t, got); finish != model.FinishReasonLength {
		t.Errorf("goinfer finish reason: got %q, want %q", finish, model.FinishReasonLength)
	}
	if got.Usage.CompletionTokens != 8 {
		t.Errorf("goinfer completion tokens: got %d, want 8", got.Usage.CompletionTokens)
	}
}

func TestParity_stopString(t *testing.T) {
	llama, gi := parityPair(t)

	msgs := user("Count from one to ten in words, separated by spaces.")

	// The stop string is a word from goinfer's own unstopped answer, so the
	// stop is certain to be reached whatever the model says.
	free, err := gi.Chat(t.Context(), greedy(msgs, nil))
	if err != nil {
		t.Fatalf("goinfer: %v", err)
	}
	freeText, _ := content(t, free)
	words := strings.Fields(freeText)
	if len(words) < 3 {
		t.Fatalf("goinfer's answer is too short to pick a stop word from: %q", freeText)
	}
	stop := words[len(words)/2]
	wantPrefix := freeText[:strings.Index(freeText, stop)]

	extra := model.D{"stop": []any{stop}}
	stopped, err := gi.Chat(t.Context(), greedy(msgs, extra))
	if err != nil {
		t.Fatalf("goinfer with stop %q: %v", stop, err)
	}
	stoppedText, finish := content(t, stopped)
	t.Logf("stop %q: goinfer %q (%s)", stop, stoppedText, finish)

	if stoppedText != wantPrefix {
		t.Errorf("stopped content: got %q, want the text before %q, %q", stoppedText, stop, wantPrefix)
	}
	if finish != model.FinishReasonStop {
		t.Errorf("finish reason: got %q, want %q", finish, model.FinishReasonStop)
	}

	// And llama.cpp, given the same stop, agrees (or parts at a near-tie).
	compareGreedy(t, llama, gi, func() model.D { return greedy(msgs, extra) })
}

func TestParity_streamingMatchesChat(t *testing.T) {
	_, gi := parityPair(t)

	msgs := user("What is the capital of Japan? Answer in one sentence.")

	full, err := gi.Chat(t.Context(), greedy(msgs, nil))
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}

	ch, err := gi.ChatStreaming(t.Context(), greedy(msgs, model.D{"stream_options": model.D{"include_usage": true}}))
	if err != nil {
		t.Fatalf("ChatStreaming: %v", err)
	}

	var (
		deltas    strings.Builder
		finals    int
		usageOnly int
	)
	for resp := range ch {
		switch {
		case len(resp.Choices) == 0 && resp.Usage != nil:
			usageOnly++
		case len(resp.Choices) > 0 && resp.Choices[0].FinishReasonPtr != nil:
			finals++
			if resp.Choices[0].FinishReason() == model.FinishReasonError {
				t.Fatalf("stream ended in error: %+v", resp.Choices[0].Delta)
			}
		case len(resp.Choices) > 0 && resp.Choices[0].Delta != nil:
			deltas.WriteString(resp.Choices[0].Delta.Content)
		}
	}

	fullText, _ := content(t, full)
	if deltas.String() != fullText {
		t.Errorf("streamed deltas %q, Chat %q", deltas.String(), fullText)
	}
	if finals != 1 || usageOnly != 1 {
		t.Errorf("got %d final and %d usage responses, want 1 and 1", finals, usageOnly)
	}
}

func TestParity_tokenize(t *testing.T) {
	llama, gi := parityPair(t)

	for _, d := range []model.D{
		{"input": "The quick brown fox jumps over the lazy dog."},
		{"input": "naïve café – 東京 🚀", "apply_template": true},
	} {
		want, err := llama.Tokenize(t.Context(), d)
		if err != nil {
			t.Fatalf("llama.cpp: %v", err)
		}
		got, err := gi.Tokenize(t.Context(), d)
		if err != nil {
			t.Fatalf("goinfer: %v", err)
		}
		if got.Tokens != want.Tokens {
			t.Errorf("tokenize %v: llama.cpp %d tokens, goinfer %d", d, want.Tokens, got.Tokens)
		}
	}
}

func getenv(key string) string { return os.Getenv(key) }
