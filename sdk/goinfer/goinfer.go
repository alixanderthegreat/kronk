// Package goinfer is a kronk.Backend that runs models on goinfer, a pure-Go
// inference engine (github.com/townsendmerino/goinfer), instead of llama.cpp.
//
//	krn, err := kronk.NewWithBackend(ctx, goinfer.Load,
//		model.WithModelFiles([]string{"/models/qwen2.5-0.5b-instruct-q8_0.gguf"}),
//	)
//
// It serves text chat (streaming and not) and tokenize for a single GGUF
// model. The request is prepared and the prompt rendered with kronk's own
// Jinja engine from the model's chat template (or Config.JinjaFile), as the
// llama.cpp backend does both, and the output goes through the same parser
// for the model's family, which splits reasoning (enable_thinking,
// reasoning_effort) from the answer and parses tool calls (tools, with
// tool_choice auto or none). Sampling honours temperature, top_k, top_p,
// min_p, seed, max_tokens, stop, repeat_penalty, repeat_last_n,
// presence_penalty and frequency_penalty. A request using anything else that
// changes the output (response_format, grammar, a forced tool_choice,
// logprobs, logit_bias, n > 1, media) is refused with an error wrapping
// errors.ErrUnsupported, as are embeddings, rerank, decisions and speech. A
// configured vision projector is not loaded.
//
// Importing the package registers it with kronk as the backend "goinfer", so
// a model whose configuration sets backend: goinfer loads on it in a program
// that links it in (cmd/kronk in this module is the kronk command with it).
//
// It runs on goinfer's CPU backend by default. Built with -tags cuda it can
// run on goinfer's native CUDA backend, which needs only the NVIDIA driver.
// These settings choose, each read from the model's backend options
// (Config.BackendOptions, model_config.yaml's backend-options) by its name,
// or else from the environment variable of that name:
//
//   - GOINFER_BACKEND: "cpu" (the default), "cuda", or "auto". A named GPU
//     backend that can't take the model fails the load rather than falling
//     back to the CPU; "auto" may choose the CPU.
//   - GOINFER_QUANT: goinfer's weight format ("" for f32, "int8", "int8int8",
//     "int4"); see goinfer's decoder.Options.Quant.
//   - GOINFER_KV_PRECISION: the GPU KV cache's precision ("" or "auto", "f32",
//     "f16", "i8"); see goinfer's decoder.Options.KVPrecision. goinfer's
//     default on CUDA is f16, which is lossy: "f32" is bit-exact.
//   - GOINFER_KV_HOST_BYTES: host memory for prefix snapshots (a byte count
//     with an optional K, M or G; default 4G, 0 off), through which a model
//     with recurrent layers resumes a conversation where the previous turn
//     left it instead of reading it all again.
//   - GOINFER_MTP: when set, a GPU model's own multi-token-prediction head
//     (a Qwen3.5 GGUF's NextN layer) drafts tokens that the model verifies in
//     one batched pass, GOINFER_MTP_DEPTH (default 3) at a time. Greedy output
//     is unchanged token for token, and sampled output keeps its
//     distribution. A greedy request with penalties decodes as before. A
//     model it can't attach to fails the load.
//   - GOINFER_VISION_DEVICE: where a model's vision tower (its mmproj) runs:
//     "cuda" by default on a CUDA model, else the CPU; "cpu" keeps it there.
//   - GOINFER_VISION_MAX_PIXELS: the area an image is resized to at most
//     before the tower (default 2097152, a 1920x1080 screenshot at full
//     size; 0 is the model family's own budget). Each 32x32 pixels is one
//     image token in the prompt.
//
// Any other option naming one of goinfer's knobs (GOINFER_CUDA_SPLIT, say)
// is passed to it over the environment's value; see goinfer's
// decoder.Options.Knobs.
package goinfer

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"github.com/ardanlabs/jinja"
	"github.com/ardanlabs/kronk/sdk/kronk"
	"github.com/ardanlabs/kronk/sdk/kronk/gguf"
	"github.com/ardanlabs/kronk/sdk/kronk/model"
	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/mtp"
	"github.com/townsendmerino/goinfer/multimodal"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// defaultKVHostBytes is the host memory prefix snapshots may hold when
// GOINFER_KV_HOST_BYTES is unset: room for a long agent conversation's KV on
// a large model. It is pinned only while a snapshot is held.
const defaultKVHostBytes = 4 << 30

// defaultMTPDepth is how many tokens the MTP head drafts per verify when
// defaultVisionMaxPixels is the image area cap when GOINFER_VISION_MAX_PIXELS
// is unset: a 1920x1080 screenshot keeps its pixels, a phone photo is scaled
// to about 2,000 image tokens.
const defaultVisionMaxPixels = 2 << 20

// GOINFER_MTP_DEPTH is unset: the fastest depth measured on Qwen3.5-27B.
const defaultMTPDepth = 3

// defaultContextWindow is the context window when the configuration sets
// none, matching the llama.cpp backend's default.
const defaultContextWindow = 8192

// Backend is a model loaded on goinfer.
type Backend struct {
	cfg     model.Config
	info    model.ModelInfo
	mdl     *decoder.Model
	tok     *tokenizer.Tokenizer
	tmpl    *jinja.Template
	parser  model.Parser // splits reasoning, answer and tool calls; nil treats all output as answer
	addBOS  bool
	bosText string
	eosText string
	stopIDs []int
	window  int
	engine  string
	mu      sync.Mutex         // one generation at a time
	session *decoder.Session   // CPU only: prefix reuse across turns; nil on a GPU
	spec    *decoder.BlockSpec // GOINFER_MTP: the MTP head's speculative decoder; nil when off
	// lastImageTurn is the last image turn's prompt and the tokens it generated, which the next image turn's parting line
	// compares its prompt with (imageParting).
	lastImageTurn []int
	// projFile is the model's mmproj (Config.ProjFile), "" when it has none; its
	// Qwen vision tower is loaded on the first image (loadVision, vision.go).
	projFile   string
	visionDev  string // GOINFER_VISION_DEVICE resolved: "" is the CPU
	visionPx   int    // GOINFER_VISION_MAX_PIXELS resolved: 0 is the family's budget
	visionOnce sync.Once
	vision     *multimodal.QwenVision
	visionErr  error
	closeErr   error
	closed     bool
}

var _ kronk.Backend = (*Backend)(nil)

// BackendName is the name the package registers itself under with
// kronk.RegisterBackend: the value of a model's Config.Backend.
const BackendName = "goinfer"

func init() { kronk.RegisterBackend(BackendName, Load) }

// setting is the backend option name, or else the environment variable.
func setting(cfg model.Config, name string) string {
	if v, ok := cfg.BackendOptions[name]; ok {
		return v
	}
	return os.Getenv(name)
}

// Load is a kronk.BackendLoader: it loads cfg.ModelFiles[0], a GGUF file.
func Load(ctx context.Context, cfg model.Config) (kronk.Backend, error) {
	b, err := load(cfg)
	if err != nil {
		return nil, err
	}

	return b, nil
}

func load(cfg model.Config) (*Backend, error) {
	if len(cfg.ModelFiles) != 1 {
		return nil, fmt.Errorf("goinfer: load: want one model file, got %d: %w", len(cfg.ModelFiles), errors.ErrUnsupported)
	}
	// The vision projector is goinfer's to load, on the first image (vision.go);
	// the config handed on below names none.
	projFile := cfg.ProjFile
	cfg.ProjFile = ""

	path := cfg.ModelFiles[0]

	header, err := gguf.ReadHeaderBytes(path)
	if err != nil {
		return nil, fmt.Errorf("goinfer: load: read gguf header: %w", err)
	}
	meta, err := gguf.ParseMetadata(header)
	if err != nil {
		return nil, fmt.Errorf("goinfer: load: parse gguf metadata: %w", err)
	}

	script, err := templateScript(cfg, meta)
	if err != nil {
		return nil, err
	}
	tmpl, err := jinja.Compile(script)
	if err != nil {
		return nil, fmt.Errorf("goinfer: load: compile chat template: %w", err)
	}

	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		return nil, fmt.Errorf("goinfer: load: tokenizer: %w", err)
	}

	engine := setting(cfg, "GOINFER_BACKEND")
	if engine == "" {
		engine = "cpu"
	}

	window := cfg.ContextWindow()
	if window <= 0 {
		window = defaultContextWindow
	}

	kvHostBytes, err := byteSize(setting(cfg, "GOINFER_KV_HOST_BYTES"), defaultKVHostBytes)
	if err != nil {
		return nil, fmt.Errorf("goinfer: load: GOINFER_KV_HOST_BYTES: %w", err)
	}

	opts := decoder.Options{
		Backend: engine,

		// Prefix snapshots in host memory: how a model with recurrent layers
		// keeps its state where the next turn parts from this one (kvScope).
		KVHostBytes: kvHostBytes,

		// The GPU KV holds the whole context window, so a long conversation
		// doesn't run past it; goinfer caps it at the model's own window and
		// fails the load if it doesn't fit beside the weights.
		ResidentContext: window,

		Quant: setting(cfg, "GOINFER_QUANT"),

		// "" is goinfer's default: an f16 KV cache on CUDA where its
		// kernels cover the family, f32 elsewhere.
		KVPrecision: setting(cfg, "GOINFER_KV_PRECISION"),

		// Build the weights in memory rather than writing a transcoded
		// sidecar file beside the model.
		DirectLoad: true,

		// A named GPU backend that can't take the model is an error, not
		// a quiet fall back to the CPU. "auto" may still choose the CPU.
		RequireBackend: engine != "cpu" && engine != "auto",
	}
	knobs := decoder.Knobs(maps.Clone(cfg.BackendOptions)) // goinfer ignores names that aren't its knobs
	mtp := setting(cfg, "GOINFER_MTP") != ""
	if mtp {
		if knobs == nil {
			knobs = decoder.Knobs{}
		}
		knobs["GOINFER_MTP"] = "1" // keep the head at load
	}
	if knobs != nil {
		opts.Knobs = &knobs
	}

	visionPx := defaultVisionMaxPixels
	if v := setting(cfg, "GOINFER_VISION_MAX_PIXELS"); v != "" {
		if visionPx, err = strconv.Atoi(v); err != nil || visionPx < 0 {
			return nil, fmt.Errorf("goinfer: load: GOINFER_VISION_MAX_PIXELS=%q: want a pixel count, or 0 for the model's own budget", v)
		}
	}

	mdl, err := decoder.Load(path, opts)
	if err != nil {
		return nil, fmt.Errorf("goinfer: load: backend %q: %w", engine, err)
	}

	b := Backend{
		cfg:      cfg,
		mdl:      mdl,
		tok:      tok,
		tmpl:     tmpl,
		addBOS:   meta["tokenizer.ggml.add_bos_token"] == "true",
		window:   window,
		engine:   mdl.EffectiveBackend(),
		projFile: projFile,
		visionPx: visionPx,
	}
	switch dev := setting(cfg, "GOINFER_VISION_DEVICE"); {
	case dev == "cpu":
	case dev != "":
		b.visionDev = dev
	case b.engine == "cuda":
		b.visionDev = "cuda"
	}
	if b.engine == "cpu" {
		b.session = mdl.NewSession(window)
	}
	if mtp {
		if b.spec, err = attachMTP(mdl, setting(cfg, "GOINFER_MTP_DEPTH")); err != nil {
			mdl.Close()
			return nil, fmt.Errorf("goinfer: load: GOINFER_MTP: %w", err)
		}
	}

	b.parser = model.SelectParser(model.Fingerprint{
		ChatTemplate: script,
		Architecture: meta["general.architecture"],
		ModelName:    meta["general.name"],
	})

	b.bosText = b.tokenText(meta, "tokenizer.ggml.bos_token_id")
	b.eosText = b.tokenText(meta, "tokenizer.ggml.eos_token_id")
	b.stopIDs = stopIDs(tok, script, meta)

	b.info = model.ModelInfo{
		ID:           strings.TrimSuffix(filepath.Base(path), filepath.Ext(path)),
		Desc:         meta["general.name"],
		Architecture: meta["general.architecture"],
		Quantization: gguf.FileTypeName(atoi(meta["general.file_type"])),
		Metadata:     meta,
		Template:     model.Template{FileName: cfg.JinjaFile, Script: script},
	}
	if fi, err := os.Stat(path); err == nil {
		b.info.Size = uint64(fi.Size())
	}

	return &b, nil
}

// attachMTP attaches the model's MTP head as a speculative decoder drafting
// GOINFER_MTP_DEPTH tokens per verify.
func attachMTP(mdl *decoder.Model, v string) (*decoder.BlockSpec, error) {
	depth := defaultMTPDepth
	if v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			return nil, fmt.Errorf("GOINFER_MTP_DEPTH=%q: want a positive number of drafts", v)
		}
		depth = n
	}
	d, err := mtp.NewDrafter(mdl.Weights(), depth)
	if err != nil {
		return nil, err
	}
	return mdl.NewBlockSpec(d, d.Taps())
}

// templateScript is Config.JinjaFile when set, else the model's own template,
// the order the llama.cpp backend uses.
func templateScript(cfg model.Config, meta map[string]string) (string, error) {
	if cfg.JinjaFile != "" {
		data, err := os.ReadFile(cfg.JinjaFile)
		if err != nil {
			return "", fmt.Errorf("goinfer: load: jinja file: %w", err)
		}
		return string(data), nil
	}

	script := meta["tokenizer.chat_template"]
	if script == "" {
		return "", fmt.Errorf("goinfer: load: the model has no chat template and no jinja file is set")
	}

	return script, nil
}

// stopIDs is the token ids that end a turn: the model's end-of-sequence and
// end-of-turn ids, and its chat family's turn-end markers.
func stopIDs(tok *tokenizer.Tokenizer, script string, meta map[string]string) []int {
	seen := map[int]bool{}
	var ids []int
	add := func(id int) {
		if id >= 0 && !seen[id] {
			seen[id] = true
			ids = append(ids, id)
		}
	}

	for _, key := range []string{"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"} {
		if v, ok := meta[key]; ok {
			add(int(atoi(v)))
		}
	}

	if t, err := chat.Detect(chat.Meta{ChatTemplate: script, HasToken: func(s string) bool { _, ok := tok.TokenID(s); return ok }}); err == nil {
		for _, id := range t.StopIDs(tok) {
			add(id)
		}
	}

	return ids
}

func (b *Backend) tokenText(meta map[string]string, key string) string {
	v, ok := meta[key]
	if !ok {
		return ""
	}

	return string(b.tok.TokenText(int(atoi(v))))
}

// byteSize reads a byte count with an optional K, M or G suffix (powers of
// 1024); "" is def and "0" is off.
func byteSize(s string, def int64) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return def, nil
	}
	mult := int64(1)
	switch strings.ToUpper(s[len(s)-1:]) {
	case "K":
		mult = 1 << 10
	case "M":
		mult = 1 << 20
	case "G":
		mult = 1 << 30
	}
	if mult > 1 {
		s = s[:len(s)-1]
	}
	n, err := strconv.ParseInt(s, 10, 64)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("want a byte count with an optional K, M or G, got %q", s)
	}
	return n * mult, nil
}

func atoi(s string) int64 {
	n, _ := strconv.ParseInt(s, 10, 64)
	return n
}

// =============================================================================

// Config returns the configuration the model was loaded with.
func (b *Backend) Config() model.Config { return b.cfg }

// ModelInfo describes the loaded model.
func (b *Backend) ModelInfo() model.ModelInfo { return b.info }

// InputCapabilities reports text chat only.
func (b *Backend) InputCapabilities() model.InputCapabilities {
	return model.InputCapabilities{Available: true, Chat: true}
}

// SystemInfo reports the engine in use.
func (b *Backend) SystemInfo() map[string]string {
	return map[string]string{"engine": "goinfer", "goinfer_backend": b.engine}
}

// IMCSessions returns nil: this backend has no IMC cache.
func (b *Backend) IMCSessions() []model.IMCSessionDetail { return nil }

// IMCSystemCaches returns nil: this backend has no IMC cache.
func (b *Backend) IMCSystemCaches() []model.IMCSystemCacheDetail { return nil }

// BatchEngineSnapshot reports no batch engine.
func (b *Backend) BatchEngineSnapshot() (model.BatchEngineSnapshot, bool) {
	return model.BatchEngineSnapshot{}, false
}

// Embeddings isn't supported.
func (b *Backend) Embeddings(ctx context.Context, d model.D) (model.EmbedReponse, error) {
	return model.EmbedReponse{}, fmt.Errorf("goinfer: embeddings: %w", errors.ErrUnsupported)
}

// Rerank isn't supported.
func (b *Backend) Rerank(ctx context.Context, d model.D) (model.RerankResponse, error) {
	return model.RerankResponse{}, fmt.Errorf("goinfer: rerank: %w", errors.ErrUnsupported)
}

// Decision isn't supported.
func (b *Backend) Decision(ctx context.Context, req model.DecisionRequest) (model.DecisionResponse, error) {
	return model.DecisionResponse{}, fmt.Errorf("goinfer: decision: %w", errors.ErrUnsupported)
}

// Speech isn't supported.
func (b *Backend) Speech(ctx context.Context, req model.SpeechRequest) (model.SpeechResponse, error) {
	return model.SpeechResponse{}, fmt.Errorf("goinfer: speech: %w", errors.ErrUnsupported)
}

// Unload releases the model. Generations in flight end with an error.
func (b *Backend) Unload(ctx context.Context) error {
	b.mu.Lock()
	defer b.mu.Unlock()

	if !b.closed {
		b.closed = true
		b.closeErr = b.mdl.Close()
		if b.vision != nil {
			b.closeErr = errors.Join(b.closeErr, b.vision.Close())
		}
	}

	return b.closeErr
}
