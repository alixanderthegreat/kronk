package kronk

import (
	"context"
	"fmt"
	"sync"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
)

// Backend is a loaded model that Kronk runs requests on. Kronk owns admission,
// streaming and shutdown; the backend owns inference.
//
// The default backend is *model.Model, which runs llama.cpp through yzma and
// is what New and NewWithContext load. Another inference engine plugs in by
// implementing Backend and passing a BackendLoader to NewWithBackend.
//
// A backend that cannot do something yet (embeddings, rerank, decisions,
// speech) returns an error that wraps errors.ErrUnsupported. Kronk passes it
// to the caller unchanged. A backend with no IMC caches or batch engine
// returns nil or false from those methods.
type Backend interface {
	Config() model.Config
	ModelInfo() model.ModelInfo
	InputCapabilities() model.InputCapabilities

	Chat(ctx context.Context, d model.D) (model.ChatResponse, error)
	ChatStreaming(ctx context.Context, d model.D) (<-chan model.ChatResponse, error)
	Embeddings(ctx context.Context, d model.D) (model.EmbedReponse, error)
	Rerank(ctx context.Context, d model.D) (model.RerankResponse, error)
	Tokenize(ctx context.Context, d model.D) (model.TokenizeResponse, error)
	Decision(ctx context.Context, req model.DecisionRequest) (model.DecisionResponse, error)
	Speech(ctx context.Context, req model.SpeechRequest) (model.SpeechResponse, error)

	IMCSessions() []model.IMCSessionDetail
	IMCSystemCaches() []model.IMCSystemCacheDetail
	BatchEngineSnapshot() (model.BatchEngineSnapshot, bool)

	Unload(ctx context.Context) error
}

// BackendLoader loads a Backend for the given configuration. The Config the
// backend reports afterwards may differ from the one it was given, when the
// model overrides settings.
type BackendLoader func(ctx context.Context, cfg model.Config) (Backend, error)

// systemInfoer is implemented by a backend that reports its own system
// information (devices, kernels) in place of llama.cpp's.
type systemInfoer interface {
	SystemInfo() map[string]string
}

// loadLlamaCpp is the default BackendLoader: llama.cpp through yzma.
func loadLlamaCpp(ctx context.Context, cfg model.Config) (Backend, error) {
	mdl, err := model.NewModel(ctx, cfg)
	if err != nil {
		// Not mdl: a nil *model.Model in a Backend is a non-nil interface.
		return nil, err
	}

	return mdl, nil
}

// llamaCppBackend is the name Config.Backend may give llama.cpp explicitly.
const llamaCppBackend = "llama.cpp"

var backends = struct {
	sync.RWMutex
	load map[string]BackendLoader
}{load: map[string]BackendLoader{}}

// RegisterBackend makes load available under name to every model whose
// Config.Backend names it, so a program that links in another engine can
// serve some of its models on it. It is meant for an engine package's init.
// It panics on an empty or taken name, or a nil loader.
func RegisterBackend(name string, load BackendLoader) {
	if name == "" || name == llamaCppBackend || load == nil {
		panic(fmt.Sprintf("kronk: register backend %q: an empty or reserved name, or a nil loader", name))
	}

	backends.Lock()
	defer backends.Unlock()

	if _, ok := backends.load[name]; ok {
		panic(fmt.Sprintf("kronk: register backend %q: already registered", name))
	}
	backends.load[name] = load
}

// registeredBackend is the loader Config.Backend names: nil for llama.cpp,
// an error for a name nothing registered.
func registeredBackend(name string) (BackendLoader, error) {
	if name == "" || name == llamaCppBackend {
		return nil, nil
	}

	backends.RLock()
	defer backends.RUnlock()

	load, ok := backends.load[name]
	if !ok {
		return nil, fmt.Errorf("backend %q is not built into this program", name)
	}

	return load, nil
}
