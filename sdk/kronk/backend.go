package kronk

import (
	"context"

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
