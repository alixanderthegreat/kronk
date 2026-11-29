//go:build goinfer_parity

package goinfer

import (
	"bufio"
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk"
	"github.com/ardanlabs/kronk/sdk/kronk/model"
)

// TestBig_againstReference runs a large model on goinfer and compares each
// answer with a reference recorded beforehand from llama.cpp (a JSON lines
// file of chat completion responses with logprobs, one per prompt), since a
// large model on both engines may not fit the devices at once. It logs, and
// fails only on errors: goinfer's resident precision (GOINFER_QUANT) may be
// lossier than the reference's format, so a divergence is information here.
//
//	KRONK_BIG_MODEL=model.gguf KRONK_BIG_PROMPTS=prompts.json KRONK_BIG_REF=ref.jsonl
func TestBig_againstReference(t *testing.T) {
	path, promptsFile, refFile := os.Getenv("KRONK_BIG_MODEL"), os.Getenv("KRONK_BIG_PROMPTS"), os.Getenv("KRONK_BIG_REF")
	if path == "" || promptsFile == "" || refFile == "" {
		t.Skip("KRONK_BIG_MODEL, KRONK_BIG_PROMPTS and KRONK_BIG_REF are not all set")
	}

	var prompts []string
	data, err := os.ReadFile(promptsFile)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &prompts); err != nil {
		t.Fatal(err)
	}

	f, err := os.Open(refFile)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	var refs []model.ChatResponse
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 1<<20), 16<<20)
	for sc.Scan() {
		if strings.TrimSpace(sc.Text()) == "" {
			continue
		}
		var r model.ChatResponse
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatalf("reference: %v", err)
		}
		refs = append(refs, r)
	}
	if len(refs) != len(prompts) {
		t.Fatalf("%d prompts, %d reference answers", len(prompts), len(refs))
	}

	start := time.Now()
	krn, err := kronk.NewWithBackend(t.Context(), Load,
		model.WithModelFiles([]string{path}),
		model.WithContextWindow(4096),
	)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer krn.Unload(t.Context())
	t.Logf("loaded on %q in %v", krn.SystemInfo()["goinfer_backend"], time.Since(start).Round(time.Second))

	var identical, nearTies int
	for i, p := range prompts {
		d := model.D{
			"messages":        user(p),
			"temperature":     0,
			"max_tokens":      96,
			"enable_thinking": false,
		}

		resp, err := krn.Chat(t.Context(), d)
		if err != nil {
			t.Fatalf("prompt %d: %v", i, err)
		}

		got, _ := content(t, resp)
		want, _ := content(t, refs[i])

		verdict := "identical"
		switch {
		case got == want:
			identical++
		default:
			if why := nearTie(refs[i], got); why == "" {
				verdict = "near-tie"
				nearTies++
			} else {
				verdict = "diverged: " + why
			}
		}

		u := resp.Usage
		t.Logf("prompt %d: %s\n  llama.cpp %q\n  goinfer   %q\n  goinfer: first token %.0f ms, decode %.1f tok/s (llama.cpp %.0f ms, %.1f tok/s)",
			i, verdict, want, got, u.TimeToFirstTokenMS, u.TokensPerSecond, refs[i].Usage.TimeToFirstTokenMS, refs[i].Usage.TokensPerSecond)
	}

	t.Logf("%d of %d identical, %d more at a near-tie", identical, len(prompts), nearTies)
}
