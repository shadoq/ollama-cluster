package llm

import (
	"context"
	"time"

	"github.com/ollama/ollama/cluster"
)

// recordRun gives the /cluster page the token counts, times and place of a
// finished generation, whatever API the request came through.
func (s *llamaServerRunner) recordRun(ctx context.Context, t llamaServerTimings, reason DoneReason) {
	id := cluster.RequestID(ctx)
	if id == 0 {
		return
	}
	run := cluster.Run{
		Tokens: cluster.Tokens{
			PromptTokens:   t.promptEvalCount(),
			PrefillTokens:  t.PromptN,
			PromptDuration: time.Duration(t.PromptMS * float64(time.Millisecond)),
			GenTokens:      t.PredictN,
			GenDuration:    time.Duration(t.PredictMS * float64(time.Millisecond)),
			DraftTokens:    t.DraftN,
			DraftAccepted:  t.DraftNAccepted,
		},
		Reason:  reason.String(),
		Place:   s.place(),
		Context: s.ContextLength(),
	}
	if t.CacheN != nil {
		run.CachedTokens = *t.CacheN
	}
	cluster.Recorder.AddRun(id, run)
}

// place is where the model runs, by the memory it takes: a model placed on a
// worker that was gone at the start runs here.
func (s *llamaServerRunner) place() string {
	if TensorParallel(s.Pid()) {
		return "tensor"
	}
	s.memoryMu.RLock()
	gpus := s.gpus
	s.memoryMu.RUnlock()

	var local, remote bool
	for _, g := range gpus {
		if s.VRAMByGPU(g.DeviceID) == 0 {
			continue
		}
		if cluster.IsRemote(g) {
			remote = true
		} else {
			local = true
		}
	}
	switch {
	case local && remote:
		return "split"
	case remote:
		return "worker"
	case local:
		return "here"
	}
	return "cpu"
}
