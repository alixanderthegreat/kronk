//go:build goinfer_parity

package goinfer

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk"
	"github.com/ardanlabs/kronk/sdk/kronk/model"
)

// TestTurns_prefixReuse measures what an agent's conversation costs turn by
// turn: each turn resends the whole history (a long system prompt, tool
// definitions, the earlier turns and their replies) plus one new message. It
// logs each turn's prompt size and first-token time; a backend that reuses
// the previous turn's processed prefix answers later turns in about the time
// of the new tokens, one that doesn't in the time of the whole prompt.
//
// KRONK_TURNS_THINKING=1 runs the conversation with thinking on, where a
// thinking template's generation tail is the start of the reply the next turn
// renders back, so the next turn keeps the whole prompt.
//
//	KRONK_TURNS_MODEL=model.gguf [KRONK_TURNS_SYSTEM_WORDS=3000] [KRONK_TURNS=4] [KRONK_TURNS_THINKING=1]
func TestTurns_prefixReuse(t *testing.T) {
	path := os.Getenv("KRONK_TURNS_MODEL")
	if path == "" {
		t.Skip("KRONK_TURNS_MODEL is not set")
	}
	words, turns := envInt("KRONK_TURNS_SYSTEM_WORDS", 3000), envInt("KRONK_TURNS", 4)
	thinking := os.Getenv("KRONK_TURNS_THINKING") == "1"

	start := time.Now()
	krn, err := kronk.NewWithBackend(t.Context(), Load,
		model.WithModelFiles([]string{path}),
		model.WithContextWindow(32768),
	)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer krn.Unload(t.Context())
	t.Logf("loaded on %q in %v", krn.SystemInfo()["goinfer_backend"], time.Since(start).Round(time.Second))

	var sys strings.Builder
	sys.WriteString("You are a careful coding agent. Rules follow.\n")
	for i := range words / 10 {
		fmt.Fprintf(&sys, "Rule %d: keep changes small, test them, and report what you ran.\n", i)
	}
	tools := []model.D{{"type": "function", "function": model.D{
		"name":        "read_file",
		"description": "Read a file",
		"parameters":  model.D{"type": "object", "properties": model.D{"path": model.D{"type": "string"}}, "required": []any{"path"}},
	}}}
	msgs := []model.D{{"role": "system", "content": sys.String()}}

	asks := []string{"Say hello in five words.", "Now name a prime number.", "Name a colour.", "Name a city.", "Name a fruit.", "Name an animal."}
	for turn := range turns {
		msgs = append(msgs, model.D{"role": "user", "content": asks[turn%len(asks)]})
		d := model.D{"messages": msgs, "tools": tools, "temperature": 0, "max_tokens": 48, "enable_thinking": thinking}

		resp, err := krn.Chat(t.Context(), d)
		if err != nil {
			t.Fatalf("turn %d: %v", turn, err)
		}
		if len(resp.Choices) == 0 || resp.Choices[0].Message == nil {
			t.Fatalf("turn %d: a response without a message: %+v", turn, resp)
		}
		reply := resp.Choices[0].Message.Content
		u := resp.Usage
		t.Logf("turn %d: %d prompt tokens (%d reused), first token %.0f ms, decode %.1f tok/s: %q",
			turn, u.PromptTokens, u.PromptTokensDetails.CachedTokens, u.TimeToFirstTokenMS, u.TokensPerSecond, reply)
		msgs = append(msgs, model.D{"role": "assistant", "content": reply})
	}
}

func envInt(key string, def int) int {
	if n, err := strconv.Atoi(os.Getenv(key)); err == nil && n > 0 {
		return n
	}
	return def
}
