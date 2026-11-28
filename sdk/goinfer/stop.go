package goinfer

import "strings"

// stopMatcher cuts generated text at the first stop string. Text arrives in
// pieces; a piece that ends with the beginning of a stop string is held back
// until the next piece shows whether the stop completes, so a caller
// streaming the released text never shows part of a stop string.
type stopMatcher struct {
	stops   []string
	pending string
}

func newStopMatcher(stops []string) *stopMatcher {
	var kept []string
	for _, s := range stops {
		if s != "" {
			kept = append(kept, s)
		}
	}

	return &stopMatcher{stops: kept}
}

// Write adds a piece. It returns the text that can be released, and the stop
// string that matched, if one did. After a match the text before the stop has
// been released and the generation should end.
func (m *stopMatcher) Write(piece string) (string, string) {
	text := m.pending + piece
	m.pending = ""

	if len(m.stops) == 0 {
		return text, ""
	}

	// The earliest stop in the text wins.
	at, matched := -1, ""
	for _, s := range m.stops {
		if i := strings.Index(text, s); i >= 0 && (at < 0 || i < at) {
			at, matched = i, s
		}
	}
	if at >= 0 {
		return text[:at], matched
	}

	// Hold back the longest tail that begins some stop string.
	hold := 0
	for _, s := range m.stops {
		for n := min(len(s)-1, len(text)); n > hold; n-- {
			if strings.HasSuffix(text, s[:n]) {
				hold = n
				break
			}
		}
	}

	m.pending = text[len(text)-hold:]
	return text[:len(text)-hold], ""
}

// Flush releases text held back when the generation ended without a stop.
func (m *stopMatcher) Flush() string {
	out := m.pending
	m.pending = ""
	return out
}
