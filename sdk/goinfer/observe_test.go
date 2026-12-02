package goinfer

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/ardanlabs/kronk/sdk/kronk/observ/metrics"
)

// A goinfer request writes the batch engine's two lines with the fields the dashboards read, and moves the metrics the
// batch engine moves: the request count by status, the prefill and request TTFT, and the decode speed.
func TestObserve_linesAndMetrics(t *testing.T) {
	const modelID = "test/observe-model"
	var lines []map[string]any
	b := &Backend{}
	b.info.ID = modelID
	b.cfg.Log = func(_ context.Context, msg string, args ...any) {
		line := map[string]any{"msg": msg}
		for i := 0; i+1 < len(args); i += 2 {
			line[args[i].(string)] = args[i+1]
		}
		lines = append(lines, line)
	}
	ctx := context.Background()

	b.observePrefill(ctx, "req-1", 1200, 900*time.Millisecond)
	b.observeDone(ctx, turn{id: "req-1", promptTokens: 1200, reused: 1000, outputTokens: 50, tokensPerSecond: 40,
		waited: 10 * time.Millisecond, ttft: 900 * time.Millisecond, total: 2 * time.Second})
	b.observeFailed(ctx, errors.New("boom"), "generate")
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	b.observeFailed(cctx, context.Canceled, "generate")

	if len(lines) != 2 {
		t.Fatalf("%d log lines, want prefill-done and slot-finished: %v", len(lines), lines)
	}
	pre, fin := lines[0], lines[1]
	if pre["msg"] != "batch-engine" || pre["status"] != "prefill-done" || pre["prompt_tokens"] != 1200 || pre["ttft"] != "900ms" {
		t.Errorf("prefill line %v", pre)
	}
	if fin["msg"] != "batch-engine" || fin["status"] != "slot-finished" || fin["total_prompt"] != 1200 || fin["output_tokens"] != 50 ||
		fin["imc_actual_reused_tokens"] != 1000 || fin["imc_match_kind"] != "append" {
		t.Errorf("finish line %v", fin)
	}

	families, err := metrics.Gatherer().Gather()
	if err != nil {
		t.Fatal(err)
	}
	counts := map[string]float64{}
	for _, f := range families {
		for _, m := range f.GetMetric() {
			labels := map[string]string{}
			for _, l := range m.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			if labels["model_id"] != modelID && labels["gen_ai_request_model"] != modelID && labels["model"] != modelID {
				continue
			}
			switch {
			case m.GetCounter() != nil:
				counts[f.GetName()+"/"+labels["status"]] += m.GetCounter().GetValue()
			case m.GetHistogram() != nil:
				counts[f.GetName()] += float64(m.GetHistogram().GetSampleCount())
			}
		}
	}
	for name, want := range map[string]float64{
		"chat_requests_total/ok": 1, "chat_requests_total/error": 1, "chat_requests_total/cancel": 1,
		"model_prefill_ttft_seconds": 1, "gen_ai_server_time_to_first_token_seconds": 1, "gen_ai_server_time_per_output_token_seconds": 1,
	} {
		if counts[name] != want {
			t.Errorf("%s = %v, want %v (all: %v)", name, counts[name], want, counts)
		}
	}
}
