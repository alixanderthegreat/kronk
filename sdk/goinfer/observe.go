package goinfer

import (
	"context"
	"errors"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk/observ/metrics"
)

// The batch engine records every chat request as metrics and as two log lines, and the dashboards read both. A goinfer
// request records the same, under the same names and fields, so one dashboard reads either engine. Slot and sequence have no
// goinfer meaning: one generation runs at a time, so both are 0.

// engineLog writes a batch-engine line through the configured logger, when there is one.
func (b *Backend) engineLog(ctx context.Context, args ...any) {
	if b.cfg.Log != nil {
		b.cfg.Log(ctx, "batch-engine", args...)
	}
}

// observePrefill records the first sampled token: ttft runs from the start of the generation (after the model lock) to it.
func (b *Backend) observePrefill(ctx context.Context, id string, promptTokens int, ttft time.Duration) {
	metrics.AddPrefillTTFT(b.info.ID, ttft)
	b.engineLog(ctx, "status", "prefill-done", "slot", 0, "seq", 0, "id", id, "prompt_tokens", promptTokens, "ttft", ttft.String())
}

// turn is one finished request's numbers.
type turn struct {
	id                   string
	promptTokens, reused int
	outputTokens         int
	tokensPerSecond      float64
	waited, ttft         time.Duration // waited: from the request's arrival to the model lock; ttft: from the lock to the first token
	total                time.Duration // from the request's arrival to its end
}

// matchKind is the prompt cache's verdict on a turn in the batch engine's words: "append" when a prefix was reused, "rebuild"
// when the whole prompt was prefilled.
func (t turn) matchKind() string {
	if t.reused > 0 {
		return "append"
	}
	return "rebuild"
}

// observeDone records a request that finished: usage, decode speed, the request's first-token latency and duration, and the
// slot-finished line.
func (b *Backend) observeDone(ctx context.Context, t turn) {
	id := b.info.ID
	metrics.AddChatCompletionsUsage(id, t.promptTokens, 0, t.outputTokens, t.outputTokens, t.promptTokens+t.outputTokens, t.tokensPerSecond)
	metrics.AddChatRequest(id, "ok")
	if t.outputTokens > 0 {
		metrics.AddRequestTTFT(id, t.waited+t.ttft)
	}
	metrics.ObserveChatRequestDuration(id, "", t.total)
	b.engineLog(ctx, "status", "slot-finished", "slot", 0, "seq", 0, "id", t.id,
		"total_prompt", t.promptTokens, "output_tokens", t.outputTokens,
		"imc_cache_mode", "goinfer", "imc_actual_reused_tokens", t.reused, "imc_match_kind", t.matchKind(),
		"tokens_per_second", t.tokensPerSecond)
}

// observeFailed records a request that ended in err: "cancel" when the caller went away, "error" otherwise.
func (b *Backend) observeFailed(ctx context.Context, err error, class string) {
	status := "error"
	if errors.Is(err, context.Canceled) || ctx.Err() != nil {
		status, class = "cancel", "cancel"
	}
	metrics.AddChatRequest(b.info.ID, status)
	metrics.AddChatError(b.info.ID, class)
}
