package goinfer

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
)

// nearTieNats is how far apart, in log-probability, llama.cpp's choice and
// goinfer's may be for a divergence between them to count as a near-tie.
const nearTieNats = 0.15

// nearTie checks that goinfer's text leaves llama.cpp's at a token where
// llama.cpp's own top candidates include the token goinfer took, within
// nearTieNats of llama.cpp's choice. It returns why not, or "" when it was.
func nearTie(want model.ChatResponse, gotText string) string {
	lp := want.Choices[0].Logprobs
	if lp == nil || len(lp.Content) == 0 {
		return "llama.cpp returned no logprobs"
	}

	prefix := ""
	for i, step := range lp.Content {
		if strings.HasPrefix(gotText, prefix+step.Token) {
			prefix += step.Token
			continue
		}

		for _, alt := range step.TopLogprobs {
			if alt.Token == step.Token || !strings.HasPrefix(gotText, prefix+alt.Token) {
				continue
			}
			if gap := step.Logprob - alt.Logprob; gap <= nearTieNats {
				return ""
			} else {
				return fmt.Sprintf("at token %d goinfer took %q, %.3f nats below llama.cpp's %q", i, alt.Token, gap, step.Token)
			}
		}

		return fmt.Sprintf("at token %d goinfer's text isn't any of llama.cpp's top candidates after %q", i, prefix)
	}

	return "goinfer's text extends past llama.cpp's"
}

func llamaSteps(steps ...model.ContentLogprob) model.ChatResponse {
	return model.ChatResponse{Choices: []model.Choice{{Logprobs: &model.Logprobs{Content: steps}}}}
}

func step(token string, logprob float32, alts ...model.TopLogprob) model.ContentLogprob {
	return model.ContentLogprob{Token: token, Logprob: logprob, TopLogprobs: alts}
}

func alt(token string, logprob float32) model.TopLogprob {
	return model.TopLogprob{Token: token, Logprob: logprob}
}

func TestNearTie(t *testing.T) {
	// llama.cpp chose "Three" over "Red" by 0.026 nats, then went on.
	tied := llamaSteps(
		step("Three", -0.921, alt("Three", -0.921), alt("Red", -0.947), alt("The", -2.236)),
		step(" primary", -0.1, alt(" primary", -0.1)),
	)

	tests := []struct {
		name string
		want model.ChatResponse
		got  string
		ok   bool
	}{
		{"diverges to the runner-up at a near-tie", tied, "Red, Yellow, Blue.", true},
		{"diverges to a candidate too far below", tied, "The colors are red, yellow and blue.", false},
		{"diverges to a token that isn't a candidate", tied, "Purple.", false},
		{"diverges later, at a confident token", tied, "Three secondary colors", false},
		{"no logprobs to judge by", model.ChatResponse{Choices: []model.Choice{{}}}, "Red", false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			why := nearTie(tt.want, tt.got)
			if (why == "") != tt.ok {
				t.Errorf("nearTie(%q): got %q, want ok=%v", tt.got, why, tt.ok)
			}
		})
	}
}
