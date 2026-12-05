package server

import (
	"log/slog"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
)

// applyTuningProfile puts the tuning profile of model from cluster.json into
// opts, over the model's own parameters. It reports whether the profile set
// draft_num_predict.
func applyTuningProfile(model string, opts *api.Options) (draftSet bool) {
	if model == "" {
		return false
	}
	t, ok := cluster.LoadTuning(model)
	if !ok {
		return false
	}
	return applyTuning(t, opts)
}

func applyTuning(t cluster.Tuning, opts *api.Options) (draftSet bool) {
	if t.Draft != nil {
		opts.DraftNumPredict = *t.Draft
		draftSet = true
	}
	if t.CPUMoE {
		opts.CPUMoE = true
		opts.MoECacheMiB = t.MoECacheMiB
	}
	return draftSet
}

// tunedParallel is the number of parallel slots the tuning profile of model
// gives it, or def when it has none.
func tunedParallel(model string, def int) int {
	if model == "" {
		return def
	}
	if t, ok := cluster.LoadTuning(model); ok && t.Parallel > 0 {
		if t.Parallel != def {
			slog.Debug("parallel slots from the tuning profile", "model", model, "parallel", t.Parallel, "default", def)
		}
		return t.Parallel
	}
	return def
}
