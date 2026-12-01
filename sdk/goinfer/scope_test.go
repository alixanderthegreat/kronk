package goinfer

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/townsendmerino/goinfer/decoder"
)

func TestKeepOf(t *testing.T) {
	tests := []struct {
		name      string
		ids, nids []int
		want      int
	}{
		{"the next turn rewrites the generation tail", []int{1, 2, 3, 9, 9}, []int{1, 2, 3, 7, 7, 7}, 3},
		{"the next turn keeps the whole prompt", []int{1, 2, 3, 4}, []int{1, 2, 3, 4, 5, 6}, 3},
		{"nothing shared", []int{1, 2}, []int{3, 4}, 0},
		{"an empty prompt", nil, []int{1}, 0},
	}
	for _, tt := range tests {
		if got := keepOf(tt.ids, tt.nids); got != tt.want {
			t.Errorf("%s: keepOf = %d, want %d", tt.name, got, tt.want)
		}
	}
}

// TestImageParting: a turn whose reuse falls far short of what it has in common with the slot names where its prompt parts from
// the previous image turn, with the ids either side; a turn that resumed, and the first image turn, get no line.
func TestImageParting(t *testing.T) {
	prev := make([]int, 200)
	for i := range prev {
		prev[i] = i
	}
	prompt := append(slices.Clone(prev[:120]), 900, 901, 902)
	if got := imageParting(prev, prompt, 0, 120); !strings.Contains(got, "parts at 120") ||
		!strings.Contains(got, "previous [108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131]") ||
		!strings.Contains(got, "this prompt [108 109 110 111 112 113 114 115 116 117 118 119 900 901 902]") ||
		!strings.Contains(got, "reused 0 of 120 rows") {
		t.Errorf("a miss: %q", got)
	}
	if got := imageParting(prev, prompt, 112, 120); got != "" {
		t.Errorf("a turn that resumed 8 rows short of its match: %q, want no line", got)
	}
	if got := imageParting(nil, prompt, 0, 120); got != "" {
		t.Errorf("the first image turn: %q, want no line", got)
	}
}

// TestCacheReadOnly: a request's cache_read_only, as JSON decodes it, as a string, or absent.
func TestCacheReadOnly(t *testing.T) {
	for _, tc := range []struct {
		v    any
		want bool
	}{{true, true}, {false, false}, {"true", true}, {"1", true}, {"false", false}, {"nonsense", false}, {nil, false}} {
		d := model.D{"messages": []model.D{}}
		if tc.v != nil {
			d["cache_read_only"] = tc.v
		}
		if got := cacheReadOnly(d); got != tc.want {
			t.Errorf("cache_read_only %#v: %v, want %v", tc.v, got, tc.want)
		}
	}
}

// TestTextTurnLine: a text turn's line splits the time before its first token into kronk's preparation, the wait
// for the model, and the copies goinfer times, beside what it reused.
func TestTextTurnLine(t *testing.T) {
	gen := &decoder.Generation{PrefillReused: 17792, PrefillSlot: 17866, PrefillMatch: 17822, KVSnapRestored: 17792,
		KVSnapRestore: 33 * time.Millisecond, CheckpointSaved: true, CheckpointSave: 4 * time.Millisecond,
		Spec: &decoder.SpecStats{Accepted: 12, Drafted: 30, Rounds: 10}}
	got := textTurnLine(18164, 120*time.Millisecond, 0, gen, 2600*time.Millisecond, 40)
	for _, want := range []string{"18164 rows, reused 17792", "slot held 17866 rows, 17822 in common", "snapshot 17792 rows in 33 ms",
		"saved true in 4 ms", "prepared 120 ms, waited 0 ms", "first token 2.60 s, 40 tokens", "drafted: 12 of 30 accepted in 10 rounds"} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in %q", want, got)
		}
	}
	if strings.Contains(got, "declined") {
		t.Errorf("a checkpoint nobody declined is reported: %q", got)
	}
}
