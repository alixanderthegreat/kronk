package goinfer

import (
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/townsendmerino/goinfer/decoder"
)

// request is a chat request this backend can serve.
type request struct {
	sampling     decoder.SamplingParams
	maxTokens    int
	stops        []string
	includeUsage bool
	vl           *vlTurn       // an image turn's input (vision.go); nil for text
	prepared     time.Duration // rendering, tokenizing and the KV scope, before the generation (the text turn's log line)
}

// object is the object every chunk of the reply carries: model.ObjectChatMedia
// for a turn the model reads images in, as the llama.cpp backend marks its
// media path, so a client can tell its images were seen; model.ObjectChatText
// otherwise.
func (r request) object() string {
	if r.vl != nil {
		return model.ObjectChatMedia
	}
	return model.ObjectChatText
}

// refusedKeys are request keys that change what the model must produce. This
// backend doesn't implement them yet; serving the request without them would
// answer a different request, so a request that uses one is refused with
// errors.ErrUnsupported rather than having the key ignored.
var refusedKeys = []string{
	"response_format",
	"grammar",
	"logprobs",
	"top_logprobs",
	"logit_bias",
	"n",
	"dry_multiplier",
	"xtc_probability",
	"adaptive_p_target",
}

// parseRequest reads the keys this backend honours from d, with kronk's own
// defaults for a model that carries no sampling metadata. contextWindow is
// the default for max_tokens.
func parseRequest(d model.D, contextWindow int) (request, error) {
	for _, key := range refusedKeys {
		if val, ok := d[key]; ok && asksForSomething(val) {
			return request{}, fmt.Errorf("goinfer: %q: %w", key, errors.ErrUnsupported)
		}
	}

	// Forcing a tool call takes the llama.cpp backend's grammar, which this
	// one doesn't have; "auto" and "none" need nothing more than the
	// template and the output parser.
	switch choice := d["tool_choice"].(type) {
	case nil:
	case string:
		if choice == "required" {
			return request{}, fmt.Errorf("goinfer: tool_choice %q: %w", choice, errors.ErrUnsupported)
		}
	default:
		return request{}, fmt.Errorf("goinfer: tool_choice naming a function: %w", errors.ErrUnsupported)
	}

	if msgs, ok := d["messages"].([]model.D); ok {
		for i, msg := range msgs {
			if _, isText := msg["content"].(string); !isText && msg["content"] != nil {
				return request{}, fmt.Errorf("goinfer: message[%d]: non-text content: %w", i, errors.ErrUnsupported)
			}
		}
	}

	req := request{
		sampling: decoder.SamplingParams{
			Temperature:   model.DefTemp,
			TopK:          int(model.DefTopK),
			TopP:          model.DefTopP,
			MinP:          model.DefMinP,
			RepeatPenalty: model.DefRepeatPenalty,
			RepeatLastN:   model.DefRepeatLastN,
		},
		maxTokens: contextWindow,
	}

	floats := []struct {
		key string
		dst *float64
	}{
		{"temperature", &req.sampling.Temperature},
		{"top_p", &req.sampling.TopP},
		{"min_p", &req.sampling.MinP},
		{"repeat_penalty", &req.sampling.RepeatPenalty},
		{"presence_penalty", &req.sampling.PresencePenalty},
		{"frequency_penalty", &req.sampling.FrequencyPenalty},
	}
	for _, f := range floats {
		if val, ok := d[f.key]; ok {
			v, err := toFloat(f.key, val)
			if err != nil {
				return request{}, err
			}
			*f.dst = v
		}
	}

	ints := []struct {
		key string
		dst *int
	}{
		{"top_k", &req.sampling.TopK},
		{"repeat_last_n", &req.sampling.RepeatLastN},
		{"max_tokens", &req.maxTokens},
	}
	for _, f := range ints {
		if val, ok := d[f.key]; ok {
			v, err := toInt(f.key, val)
			if err != nil {
				return request{}, err
			}
			*f.dst = v
		}
	}

	if val, ok := d["seed"]; ok {
		v, err := toInt("seed", val)
		if err != nil {
			return request{}, err
		}
		req.sampling.Seed = int64(v)
	}

	if req.maxTokens <= 0 {
		req.maxTokens = contextWindow
	}

	stops, err := toStrings("stop", d["stop"])
	if err != nil {
		return request{}, err
	}
	req.stops = stops

	if opts, ok := d["stream_options"].(model.D); ok {
		if v, ok := opts["include_usage"].(bool); ok {
			req.includeUsage = v
		}
	}

	return req, nil
}

// asksForSomething reports whether a value of a refused key asks for the
// feature, rather than being the value that asks for nothing (false, 0, 1 for
// n, an empty list or object, null) that clients send routinely.
func asksForSomething(val any) bool {
	switch v := val.(type) {
	case nil:
		return false
	case bool:
		return v
	case string:
		return v != "" && v != "none"
	case []any:
		return len(v) > 0
	case []model.D:
		return len(v) > 0
	case model.D:
		return len(v) > 0
	case map[string]any:
		return len(v) > 0
	}

	n, err := toFloat("", val)
	if err != nil {
		return true
	}

	// n: 1 is one choice, the default.
	return n != 0 && n != 1
}

func toFloat(key string, val any) (float64, error) {
	switch v := val.(type) {
	case float64:
		return v, nil
	case float32:
		return float64(v), nil
	case int:
		return float64(v), nil
	case int32:
		return float64(v), nil
	case int64:
		return float64(v), nil
	case json.Number:
		return v.Float64()
	case string:
		return strconv.ParseFloat(v, 64)
	}

	return 0, fmt.Errorf("goinfer: %q: not a number: %T", key, val)
}

func toInt(key string, val any) (int, error) {
	f, err := toFloat(key, val)
	if err != nil {
		return 0, err
	}

	return int(f), nil
}

func toStrings(key string, val any) ([]string, error) {
	switch v := val.(type) {
	case nil:
		return nil, nil
	case string:
		return []string{v}, nil
	case []string:
		return v, nil
	case []any:
		out := make([]string, 0, len(v))
		for _, item := range v {
			s, ok := item.(string)
			if !ok {
				return nil, fmt.Errorf("goinfer: %q: not a string: %T", key, item)
			}
			out = append(out, s)
		}
		return out, nil
	}

	return nil, fmt.Errorf("goinfer: %q: not a string or list of strings: %T", key, val)
}
