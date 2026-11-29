package kronk

import (
	"context"
	"errors"
	"testing"

	"github.com/ardanlabs/kronk/sdk/kronk/model"
)

// fakeBackend is a Backend that is not llama.cpp: it records what Kronk asked
// of it and answers from fixed values.
type fakeBackend struct {
	cfg      model.Config
	info     model.ModelInfo
	chats    int
	unloaded bool
}

func (f *fakeBackend) Config() model.Config       { return f.cfg }
func (f *fakeBackend) ModelInfo() model.ModelInfo { return f.info }
func (f *fakeBackend) InputCapabilities() model.InputCapabilities {
	return model.InputCapabilities{}
}

func (f *fakeBackend) Chat(ctx context.Context, d model.D) (model.ChatResponse, error) {
	f.chats++
	return model.ChatResponse{ID: "fake-chat"}, nil
}

func (f *fakeBackend) ChatStreaming(ctx context.Context, d model.D) (<-chan model.ChatResponse, error) {
	ch := make(chan model.ChatResponse, 1)
	ch <- model.ChatResponse{ID: "fake-stream"}
	close(ch)
	return ch, nil
}

func (f *fakeBackend) Embeddings(ctx context.Context, d model.D) (model.EmbedReponse, error) {
	return model.EmbedReponse{}, errors.ErrUnsupported
}

func (f *fakeBackend) Rerank(ctx context.Context, d model.D) (model.RerankResponse, error) {
	return model.RerankResponse{}, errors.ErrUnsupported
}

func (f *fakeBackend) Tokenize(ctx context.Context, d model.D) (model.TokenizeResponse, error) {
	return model.TokenizeResponse{Tokens: 3}, nil
}

func (f *fakeBackend) Decision(ctx context.Context, req model.DecisionRequest) (model.DecisionResponse, error) {
	return model.DecisionResponse{}, errors.ErrUnsupported
}

func (f *fakeBackend) Speech(ctx context.Context, req model.SpeechRequest) (model.SpeechResponse, error) {
	return model.SpeechResponse{}, errors.ErrUnsupported
}

func (f *fakeBackend) IMCSessions() []model.IMCSessionDetail         { return nil }
func (f *fakeBackend) IMCSystemCaches() []model.IMCSystemCacheDetail { return nil }
func (f *fakeBackend) BatchEngineSnapshot() (model.BatchEngineSnapshot, bool) {
	return model.BatchEngineSnapshot{}, false
}

func (f *fakeBackend) Unload(ctx context.Context) error {
	f.unloaded = true
	return nil
}

func newFakeKronk(t *testing.T, info model.ModelInfo) (*Kronk, *fakeBackend) {
	t.Helper()

	fake := &fakeBackend{
		cfg:  model.NewConfig(),
		info: info,
	}

	load := func(ctx context.Context, cfg model.Config) (Backend, error) {
		fake.cfg = cfg
		return fake, nil
	}

	krn, err := NewWithBackend(t.Context(), load)
	if err != nil {
		t.Fatalf("NewWithBackend: %v", err)
	}

	return krn, fake
}

func TestNewWithBackend_runsWithoutLlamaCpp(t *testing.T) {
	// NewWithBackend must not need Init: a backend that isn't llama.cpp
	// doesn't load llama.cpp's libraries.
	krn, _ := newFakeKronk(t, model.ModelInfo{ID: "fake-model"})

	if got := krn.ModelInfo().ID; got != "fake-model" {
		t.Errorf("ModelInfo().ID: got %q, want %q", got, "fake-model")
	}
	if got := krn.ModelID(); got != "fake-model" {
		t.Errorf("ModelID(): got %q, want %q", got, "fake-model")
	}
	if krn.SystemInfo() == nil {
		t.Error("SystemInfo(): got nil, want a map, empty when llama.cpp isn't loaded")
	}
}

func TestNewWithBackend_requestsReachTheBackend(t *testing.T) {
	krn, fake := newFakeKronk(t, model.ModelInfo{ID: "fake-model"})
	chat := model.D{"messages": []model.D{{"role": "user", "content": "hello"}}}

	resp, err := krn.Chat(t.Context(), chat)
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if resp.ID != "fake-chat" || fake.chats != 1 {
		t.Errorf("Chat: got ID %q after %d backend calls, want %q after 1", resp.ID, fake.chats, "fake-chat")
	}

	ch, err := krn.ChatStreaming(t.Context(), chat)
	if err != nil {
		t.Fatalf("ChatStreaming: %v", err)
	}
	var ids []string
	for r := range ch {
		ids = append(ids, r.ID)
	}
	if len(ids) != 1 || ids[0] != "fake-stream" {
		t.Errorf("ChatStreaming: got %v, want [fake-stream]", ids)
	}

	tok, err := krn.Tokenize(t.Context(), model.D{"input": "abc"})
	if err != nil {
		t.Fatalf("Tokenize: %v", err)
	}
	if tok.Tokens != 3 {
		t.Errorf("Tokenize: got %d tokens, want 3", tok.Tokens)
	}

	if krn.ActiveStreams() != 0 {
		t.Errorf("ActiveStreams after the calls returned: got %d, want 0", krn.ActiveStreams())
	}
}

func TestNewWithBackend_unsupportedIsErrUnsupported(t *testing.T) {
	// An embedding model whose backend can't embed yet: the backend's
	// errors.ErrUnsupported must reach the caller unchanged.
	krn, _ := newFakeKronk(t, model.ModelInfo{ID: "fake-embed", IsEmbedModel: true})

	_, err := krn.Embeddings(t.Context(), model.D{"input": "abc"})
	if !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("Embeddings: got %v, want an error that is errors.ErrUnsupported", err)
	}
}

func TestNewWithBackend_unloadReachesTheBackend(t *testing.T) {
	krn, fake := newFakeKronk(t, model.ModelInfo{ID: "fake-model"})

	if err := krn.Unload(t.Context()); err != nil {
		t.Fatalf("Unload: %v", err)
	}
	if !fake.unloaded {
		t.Error("Unload: the backend's Unload wasn't called")
	}
}

func TestNewWithBackend_loaderErrorIsReturned(t *testing.T) {
	want := errors.New("no such engine")
	load := func(ctx context.Context, cfg model.Config) (Backend, error) {
		return nil, want
	}

	if _, err := NewWithBackend(t.Context(), load); !errors.Is(err, want) {
		t.Errorf("NewWithBackend: got %v, want %v", err, want)
	}
}

func TestModelModelIsABackend(t *testing.T) {
	var _ Backend = (*model.Model)(nil)
}

func TestNewWithContext_registeredBackend(t *testing.T) {
	fake := &fakeBackend{}
	RegisterBackend("fake-registered", func(ctx context.Context, cfg model.Config) (Backend, error) {
		fake.cfg = cfg
		return fake, nil
	})

	// No Init: a registered engine doesn't need llama.cpp.
	krn, err := NewWithContext(t.Context(), func(c *model.Config) {
		c.Backend = "fake-registered"
		c.BackendOptions = map[string]string{"k": "v"}
	})
	if err != nil {
		t.Fatalf("new: %v", err)
	}
	if got := fake.cfg.BackendOptions["k"]; got != "v" {
		t.Errorf("the loader got options %v, want k=v", fake.cfg.BackendOptions)
	}
	if err := krn.Unload(t.Context()); err != nil {
		t.Fatal(err)
	}
	if !fake.unloaded {
		t.Error("unloading Kronk didn't unload the registered backend")
	}

	if _, err := NewWithContext(t.Context(), func(c *model.Config) { c.Backend = "not-built-in" }); err == nil {
		t.Error("a backend nothing registered loaded")
	}
}

func TestRegisterBackend_refuses(t *testing.T) {
	load := func(ctx context.Context, cfg model.Config) (Backend, error) { return &fakeBackend{}, nil }
	RegisterBackend("fake-twice", load)

	for _, tc := range []struct {
		name string
		load BackendLoader
	}{{"", load}, {"llama.cpp", load}, {"fake-nil", nil}, {"fake-twice", load}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("RegisterBackend(%q) didn't panic", tc.name)
				}
			}()
			RegisterBackend(tc.name, tc.load)
		}()
	}
}
