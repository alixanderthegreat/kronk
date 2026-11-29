package goinfer

import (
	"strings"
	"testing"
)

// feed writes pieces to a stopMatcher and returns the text it released, the
// stop string that matched ("" if none), and the text released by Flush.
func feed(stops []string, pieces ...string) (released string, matched string, flushed string) {
	m := newStopMatcher(stops)

	var b strings.Builder
	for _, p := range pieces {
		out, hit := m.Write(p)
		b.WriteString(out)
		if hit != "" {
			return b.String(), hit, ""
		}
	}

	return b.String(), "", m.Flush()
}

func TestStopMatcher(t *testing.T) {
	tests := []struct {
		name     string
		stops    []string
		pieces   []string
		released string
		matched  string
		flushed  string
	}{
		{
			name:     "no stops releases everything at once",
			pieces:   []string{"Hello", ", ", "world"},
			released: "Hello, world",
		},
		{
			name:     "a stop inside one piece cuts the text before it",
			stops:    []string{"END"},
			pieces:   []string{"one two END three"},
			released: "one two ",
			matched:  "END",
		},
		{
			name:     "a stop split across pieces is held back, then cut",
			stops:    []string{"</done>"},
			pieces:   []string{"answer </do", "ne> trailing"},
			released: "answer ",
			matched:  "</done>",
		},
		{
			name:     "a held-back prefix that doesn't complete is released",
			stops:    []string{"</done>"},
			pieces:   []string{"a </do", "g> b"},
			released: "a </dog> b",
		},
		{
			name:     "a prefix still held at the end comes out of Flush",
			stops:    []string{"STOP"},
			pieces:   []string{"text ST"},
			released: "text ",
			flushed:  "ST",
		},
		{
			name:     "the earliest of several stops wins",
			stops:    []string{"bb", "a"},
			pieces:   []string{"xxbbya"},
			released: "xx",
			matched:  "bb",
		},
		{
			name:     "empty stop strings are ignored",
			stops:    []string{""},
			pieces:   []string{"keep all"},
			released: "keep all",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			released, matched, flushed := feed(tt.stops, tt.pieces...)
			if released != tt.released || matched != tt.matched || flushed != tt.flushed {
				t.Errorf("got released %q, matched %q, flushed %q; want %q, %q, %q",
					released, matched, flushed, tt.released, tt.matched, tt.flushed)
			}
		})
	}
}
