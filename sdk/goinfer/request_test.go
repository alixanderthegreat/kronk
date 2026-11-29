package goinfer

import (
	"errors"
	"testing"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
)

func userMessage(text string) []model.D {
	return []model.D{{"role": "user", "content": text}}
}

func TestParseRequest_supportedKeys(t *testing.T) {
	d := model.D{
		"messages":          userMessage("hi"),
		"temperature":       0.5,
		"top_k":             40,
		"top_p":             0.9,
		"min_p":             0.05,
		"seed":              7,
		"max_tokens":        64,
		"stop":              []any{"END", "STOP"},
		"repeat_penalty":    1.1,
		"repeat_last_n":     32,
		"presence_penalty":  0.2,
		"frequency_penalty": 0.3,
		"stream":            true,
		"stream_options":    model.D{"include_usage": true},
	}

	req, err := parseRequest(d, 2048)
	if err != nil {
		t.Fatalf("parseRequest: %v", err)
	}

	sp := req.sampling
	if sp.Temperature != 0.5 || sp.TopK != 40 || sp.TopP != 0.9 || sp.MinP != 0.05 || sp.Seed != 7 {
		t.Errorf("sampling: got %+v", sp)
	}
	if sp.RepeatPenalty != 1.1 || sp.RepeatLastN != 32 || sp.PresencePenalty != 0.2 || sp.FrequencyPenalty != 0.3 {
		t.Errorf("penalties: got %+v", sp)
	}
	if req.maxTokens != 64 {
		t.Errorf("maxTokens: got %d, want 64", req.maxTokens)
	}
	if len(req.stops) != 2 || req.stops[0] != "END" || req.stops[1] != "STOP" {
		t.Errorf("stops: got %q, want [END STOP]", req.stops)
	}
	if !req.includeUsage {
		t.Error("includeUsage: got false, want true")
	}
}

func TestParseRequest_defaults(t *testing.T) {
	req, err := parseRequest(model.D{"messages": userMessage("hi")}, 2048)
	if err != nil {
		t.Fatalf("parseRequest: %v", err)
	}

	// kronk's own defaults for a model with no sampling metadata.
	if got := req.sampling.Temperature; got != float64(model.DefTemp) {
		t.Errorf("Temperature: got %v, want %v", got, model.DefTemp)
	}
	if got := req.sampling.TopK; got != int(model.DefTopK) {
		t.Errorf("TopK: got %v, want %v", got, model.DefTopK)
	}
	if got := req.sampling.TopP; got != float64(model.DefTopP) {
		t.Errorf("TopP: got %v, want %v", got, model.DefTopP)
	}
	if req.maxTokens != 2048 {
		t.Errorf("maxTokens: got %d, want the context window, 2048", req.maxTokens)
	}
}

func TestParseRequest_temperatureZeroIsGreedy(t *testing.T) {
	req, err := parseRequest(model.D{"messages": userMessage("hi"), "temperature": 0}, 2048)
	if err != nil {
		t.Fatalf("parseRequest: %v", err)
	}
	if req.sampling.Temperature != 0 {
		t.Errorf("Temperature: got %v, want 0 (greedy)", req.sampling.Temperature)
	}
}

func TestParseRequest_stopAsString(t *testing.T) {
	req, err := parseRequest(model.D{"messages": userMessage("hi"), "stop": "END"}, 2048)
	if err != nil {
		t.Fatalf("parseRequest: %v", err)
	}
	if len(req.stops) != 1 || req.stops[0] != "END" {
		t.Errorf("stops: got %q, want [END]", req.stops)
	}
}

func TestParseRequest_unsupportedKeysAreRefused(t *testing.T) {
	// Each of these changes what the model must do. Ignoring one would
	// return an answer to a different request, so each is refused by name.
	unsupported := map[string]any{
		"tool_choice":     "required", // forcing a call takes a grammar
		"response_format": model.D{"type": "json_object"},
		"grammar":         "root ::= \"x\"",
		"logprobs":        true,
		"top_logprobs":    2,
		"logit_bias":      model.D{"1": 5},
		"n":               2,
	}

	for key, val := range unsupported {
		t.Run(key, func(t *testing.T) {
			d := model.D{"messages": userMessage("hi"), key: val}
			_, err := parseRequest(d, 2048)
			if !errors.Is(err, errors.ErrUnsupported) {
				t.Errorf("parseRequest with %q: got %v, want errors.ErrUnsupported", key, err)
			}
		})
	}
}

func TestParseRequest_toolsAndThinkingPass(t *testing.T) {
	tools := []model.D{{"type": "function", "function": model.D{"name": "f"}}}
	for _, d := range []model.D{
		{"tools": tools},
		{"tools": tools, "tool_choice": "auto"},
		{"tools": tools, "tool_choice": "none"},
		{"enable_thinking": true, "reasoning_effort": "high"},
	} {
		d["messages"] = userMessage("hi")
		if _, err := parseRequest(d, 2048); err != nil {
			t.Errorf("parseRequest(%v): %v", d, err)
		}
	}

	named := model.D{"messages": userMessage("hi"), "tools": tools,
		"tool_choice": model.D{"type": "function", "function": model.D{"name": "f"}}}
	if _, err := parseRequest(named, 2048); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("a tool_choice naming a function: got %v, want errors.ErrUnsupported", err)
	}
}

func TestParseRequest_harmlessValuesOfUnsupportedKeysPass(t *testing.T) {
	// A key at the value that asks for nothing is not refused: clients send
	// logprobs: false and n: 1 routinely.
	d := model.D{"messages": userMessage("hi"), "logprobs": false, "n": 1, "tools": []any{}}
	if _, err := parseRequest(d, 2048); err != nil {
		t.Errorf("parseRequest: got %v, want nil", err)
	}
}

func TestParseRequest_mediaIsRefused(t *testing.T) {
	d := model.D{"messages": []model.D{{"role": "user", "content": []byte{0x89, 'P', 'N', 'G'}}}}
	if _, err := parseRequest(d, 2048); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("parseRequest with media content: got %v, want errors.ErrUnsupported", err)
	}
}

// TestSamplingDefaults_fromModelConfig holds the backend to model_config.yaml's
// sampling-parameters as the llama.cpp backend honors them: a request that
// leaves a key out takes the model's configured value, a request that sets it
// keeps its own, an unset (zero) config value leaves kronk's default, and the
// request map is not modified.
func TestSamplingDefaults_fromModelConfig(t *testing.T) {
	b := &Backend{cfg: model.Config{DefaultParams: model.Params{Temperature: 0.4, TopK: 32, TopP: 0.9}}}

	d := model.D{"messages": userMessage("hi")}
	req, err := parseRequest(b.withSamplingDefaults(d), 2048)
	if err != nil {
		t.Fatal(err)
	}
	if s := req.sampling; float32(s.Temperature) != 0.4 || s.TopK != 32 || float32(s.TopP) != 0.9 {
		t.Errorf("configured defaults not applied: temperature %v top_k %v top_p %v, want 0.4 32 0.9", s.Temperature, s.TopK, s.TopP)
	}
	if s := req.sampling; s.MinP != model.DefMinP || s.RepeatLastN != model.DefRepeatLastN {
		t.Errorf("an unset config value replaced kronk's default: min_p %v repeat_last_n %v", s.MinP, s.RepeatLastN)
	}
	if len(d) != 1 {
		t.Errorf("the request map was modified: %v", d)
	}

	req, err = parseRequest(b.withSamplingDefaults(model.D{"messages": userMessage("hi"), "temperature": 0.7, "top_k": 5}), 2048)
	if err != nil {
		t.Fatal(err)
	}
	if s := req.sampling; s.Temperature != 0.7 || s.TopK != 5 || float32(s.TopP) != 0.9 {
		t.Errorf("request values must win: temperature %v top_k %v top_p %v, want 0.7 5 0.9", s.Temperature, s.TopK, s.TopP)
	}
}
