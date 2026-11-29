//go:build goinfer_parity

package goinfer

import (
	"testing"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestParityProbe_firstToken prints both engines' top candidates for the
// first token of a prompt, to tell a near-tie between engines (both rank the
// same two tokens within a hair) from a bug (a different distribution). Set
// KRONK_PARITY_PROBE to the user message.
func TestParityProbe_firstToken(t *testing.T) {
	text := getenv("KRONK_PARITY_PROBE")
	if text == "" {
		t.Skip("KRONK_PARITY_PROBE is not set")
	}

	llama, _ := parityPair(t)

	d := greedy(user(text), model.D{"max_tokens": 1, "logprobs": true, "top_logprobs": 5})
	resp, err := llama.Chat(t.Context(), d)
	if err != nil {
		t.Fatalf("llama.cpp: %v", err)
	}
	if lp := resp.Choices[0].Logprobs; lp != nil && len(lp.Content) > 0 {
		for _, top := range lp.Content[0].TopLogprobs {
			t.Logf("llama.cpp %-12q %.4f", top.Token, top.Logprob)
		}
	}

	b, err := load(model.NewConfig(model.WithModelFiles([]string{getenv("KRONK_PARITY_MODEL")}), model.WithContextWindow(parityWindow)))
	if err != nil {
		t.Fatalf("goinfer load: %v", err)
	}
	defer b.Unload(t.Context())

	prompt, err := b.renderPrompt(model.D{"messages": user(text)})
	if err != nil {
		t.Fatal(err)
	}
	ids, err := b.tok.Encode(prompt, b.addBOS)
	if err != nil {
		t.Fatal(err)
	}

	tokens, gen := b.mdl.Generate(t.Context(), ids, 1, decoder.SamplingParams{Logprobs: true, TopLogprobs: 5})
	for range tokens {
	}
	if err := gen.Err(); err != nil {
		t.Fatal(err)
	}
	for _, info := range gen.Logprobs {
		for _, top := range info.Top {
			t.Logf("goinfer   %-12q %.4f", string(b.tok.TokenText(top.ID)), top.Logprob)
		}
	}
}
