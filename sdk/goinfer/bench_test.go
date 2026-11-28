//go:build goinfer_parity

package goinfer

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk"
	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/townsendmerino/goinfer/decoder"
)

// TestParity_engine fails a run that asked for a GPU backend and got
// another: without it, a run that silently fell back to the CPU would pass
// the parity suite while testing nothing on the GPU.
func TestParity_engine(t *testing.T) {
	_, gi := parityPair(t)

	want := os.Getenv("GOINFER_BACKEND")
	got := gi.SystemInfo()["goinfer_backend"]
	t.Logf("goinfer runs on %q", got)

	if want != "" && want != "auto" && got != want {
		t.Errorf("GOINFER_BACKEND=%q, but goinfer runs on %q", want, got)
	}
}

// TestBench_decode times the same greedy generation on both backends and
// logs prompt time and decode speed. llama.cpp offloads every layer to the
// GPU here (the parity pair keeps it on the CPU), so with GOINFER_BACKEND=cuda
// it compares the two engines on the same device. Set KRONK_BENCH=1.
func TestBench_decode(t *testing.T) {
	if os.Getenv("KRONK_BENCH") == "" {
		t.Skip("KRONK_BENCH is not set")
	}

	_, gi := parityPair(t)

	llamaGPU, err := kronk.NewWithContext(t.Context(),
		model.WithModelFiles([]string{os.Getenv("KRONK_PARITY_MODEL")}),
		model.WithContextWindow(parityWindow),
		model.WithNSeqMax(1),
		// Kronk's 0 (the default) is every layer on the GPU.
		model.WithNGpuLayers(0),
	)
	if err != nil {
		t.Fatalf("llama.cpp on the GPU: %v", err)
	}
	defer llamaGPU.Unload(context.Background())

	d := func() model.D {
		return greedy(user("Write a detailed, multi-paragraph story about a lighthouse keeper who finds a map."),
			model.D{"max_tokens": 256})
	}

	run := func(name string, krn *kronk.Kronk) {
		// One warm-up, then three timed runs.
		if _, err := krn.Chat(t.Context(), d()); err != nil {
			t.Fatalf("%s warm-up: %v", name, err)
		}

		for i := range 3 {
			start := time.Now()
			resp, err := krn.Chat(t.Context(), d())
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			u := resp.Usage
			t.Logf("%-14s run %d: %3d prompt + %3d generated tokens, first token %6.1f ms, decode %6.1f tok/s, wall %v",
				name, i+1, u.PromptTokens, u.CompletionTokens, u.TimeToFirstTokenMS, u.TokensPerSecond, time.Since(start).Round(time.Millisecond))
		}
	}

	run("llama.cpp gpu", llamaGPU)
	run("goinfer "+gi.SystemInfo()["goinfer_backend"], gi)
}

// TestBench_goinferDirect generates on goinfer's decoder directly, without
// Kronk or this backend's sampling settings, and logs what goinfer reports
// about where the generation ran: it tells a slow backend from a slow
// configuration. Set KRONK_BENCH=1.
func TestBench_goinferDirect(t *testing.T) {
	if os.Getenv("KRONK_BENCH") == "" {
		t.Skip("KRONK_BENCH is not set")
	}

	b, err := load(model.NewConfig(model.WithModelFiles([]string{os.Getenv("KRONK_PARITY_MODEL")}), model.WithContextWindow(parityWindow)))
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer b.Unload(context.Background())

	t.Logf("backend report: %s", b.mdl.BackendReport())

	prompt, err := b.renderPrompt(model.D{"messages": user("Write a detailed, multi-paragraph story about a lighthouse keeper who finds a map.")})
	if err != nil {
		t.Fatal(err)
	}
	ids, err := b.tok.Encode(prompt, b.addBOS)
	if err != nil {
		t.Fatal(err)
	}

	settings := map[string]decoder.SamplingParams{
		"greedy only":    {StopIDs: b.stopIDs},
		"this backend's": {StopIDs: b.stopIDs, TopK: int(model.DefTopK), TopP: model.DefTopP, RepeatPenalty: model.DefRepeatPenalty, RepeatLastN: model.DefRepeatLastN},
	}

	for name, sp := range settings {
		for i := range 2 {
			start := time.Now()
			tokens, gen := b.mdl.Generate(t.Context(), ids, 256, sp)
			n := 0
			for range tokens {
				n++
			}
			if err := gen.Err(); err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			el := time.Since(start)
			t.Logf("%-15s run %d: %d tokens in %v (%.1f tok/s overall), resident declined: %q",
				name, i+1, n, el.Round(time.Millisecond), float64(n)/el.Seconds(), gen.ResidentDeclined)
		}
	}
}
