//go:build goinfer_parity

package goinfer

import (
	"context"
	"testing"

	"github.com/ardanlabs/kronk/sdk/kronk"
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

// TestParityProbe_cudaVsCPU generates the same prompts greedily on goinfer's
// CPU path (its own oracle) and on the backend GOINFER_BACKEND names, twice
// on the latter, and logs where they part and by how much. Run twice, a
// difference between the two GPU runs points at state carried between
// requests rather than arithmetic. Set KRONK_PARITY_PROBE_GPU=1.
func TestParityProbe_cudaVsCPU(t *testing.T) {
	if getenv("KRONK_PARITY_PROBE_GPU") == "" {
		t.Skip("KRONK_PARITY_PROBE_GPU is not set")
	}

	path := getenv("KRONK_PARITY_MODEL")
	cfg := model.NewConfig(model.WithModelFiles([]string{path}), model.WithContextWindow(parityWindow))

	gpu, err := load(cfg)
	if err != nil {
		t.Fatalf("load gpu: %v", err)
	}
	defer gpu.Unload(t.Context())

	cpu, err := decoder.Load(path, decoder.Options{Backend: "cpu", DirectLoad: true})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer cpu.Close()

	t.Logf("gpu backend: %s", gpu.mdl.BackendReport())

	prompts := []string{
		"Count from one to ten in words, separated by spaces.",
		"What is 17 times 23? Reply with the number only.",
		"Why is the sky blue?",
	}

	type step struct {
		id  int
		lp  float64
		top []decoder.TokenLogprob
	}
	run := func(m *decoder.Model, ids []int) []step {
		tokens, gen := m.Generate(t.Context(), ids, 12, decoder.SamplingParams{Logprobs: true, TopLogprobs: 3, StopIDs: gpu.stopIDs})
		for range tokens {
		}
		if err := gen.Err(); err != nil {
			t.Fatal(err)
		}
		out := make([]step, len(gen.Logprobs))
		for i, li := range gen.Logprobs {
			out[i] = step{li.ID, li.Logprob, li.Top}
		}
		return out
	}
	text := func(s []step) string {
		ids := make([]int, len(s))
		for i := range s {
			ids[i] = s[i].id
		}
		out, _ := gpu.tok.Decode(ids)
		return out
	}

	for _, p := range prompts {
		prompt, _ := gpu.renderPrompt(model.D{"messages": user(p)})
		ids, _ := gpu.tok.Encode(prompt, gpu.addBOS)

		ref := run(cpu, ids)
		t.Logf("%q", p)
		t.Logf("  cpu    %q", text(ref))

		for r := 1; r <= 2; r++ {
			got := run(gpu.mdl, ids)
			maxGap := 0.0
			for i := 0; i < min(len(ref), len(got)); i++ {
				if ref[i].id != got[i].id {
					t.Logf("  gpu %d  %q  parts at step %d", r, text(got), i)
					break
				}
				if d := ref[i].lp - got[i].lp; d > maxGap || -d > maxGap {
					maxGap = max(d, -d)
				}
			}
			t.Logf("  gpu %d  %q  (max |logprob diff| on the shared steps %.4f)", r, text(got), maxGap)
		}
	}
}

// TestParityProbe_llamaGPUvsCPU is the yardstick for the GPU parity runs: the
// same prompts on llama.cpp's CPU path and its GPU path, reporting where they
// part and how far apart llama.cpp's CPU run ranked the GPU's choice. Set
// KRONK_PARITY_PROBE_GPU=1 with a GPU visible.
func TestParityProbe_llamaGPUvsCPU(t *testing.T) {
	if getenv("KRONK_PARITY_PROBE_GPU") == "" {
		t.Skip("KRONK_PARITY_PROBE_GPU is not set")
	}

	llamaCPU, _ := parityPair(t)

	llamaGPU, err := kronk.NewWithContext(t.Context(),
		model.WithModelFiles([]string{getenv("KRONK_PARITY_MODEL")}),
		model.WithContextWindow(parityWindow),
		model.WithNSeqMax(1),
		model.WithNGpuLayers(0), // Kronk's 0 is every layer on the GPU
	)
	if err != nil {
		t.Fatalf("llama.cpp on the GPU: %v", err)
	}
	defer llamaGPU.Unload(context.Background())

	for _, p := range []string{
		"Count from one to ten in words, separated by spaces.",
		"What is 17 times 23? Reply with the number only.",
		"Why is the sky blue?",
		"Name three primary colors, comma separated.",
		"What is the capital of France? Answer in one sentence.",
	} {
		d := func() model.D { return greedy(user(p), model.D{"max_tokens": 24}) }

		cd := d()
		cd["logprobs"] = true
		cd["top_logprobs"] = 5
		cpuResp, err := llamaCPU.Chat(t.Context(), cd)
		if err != nil {
			t.Fatal(err)
		}
		gpuResp, err := llamaGPU.Chat(t.Context(), d())
		if err != nil {
			t.Fatal(err)
		}

		cpuText, _ := content(t, cpuResp)
		gpuText, _ := content(t, gpuResp)
		verdict := "identical"
		if cpuText != gpuText {
			verdict = nearTie(cpuResp, gpuText)
			if verdict == "" {
				verdict = "near-tie (within 0.15 nats)"
			}
		}
		t.Logf("%q\n  cpu %q\n  gpu %q\n  %s", p, cpuText, gpuText, verdict)
	}
}
