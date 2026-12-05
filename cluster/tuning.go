package cluster

import (
	"fmt"
	"strings"
	"time"
)

// MaxTuneParallel bounds the parallel slots a tuning profile may give a model.
const MaxTuneParallel = 64

// Tuning holds the run settings of one model on this machine, chosen by
// `ollama cluster bench --tune` or set by hand with `ollama cluster tune`.
// cluster.json lives next to the models of one machine, so a profile is
// measured on, and applies to, that machine only.
//
// The settings sit between the model's own parameters (Modelfile) and the
// options of a request: a profile overrides draft_num_predict 4 from a
// Modelfile, an application that sends draft_num_predict itself wins.
type Tuning struct {
	// Draft is draft_num_predict: how many tokens MTP or a draft model
	// guesses ahead; 0 turns speculative decoding off. Unset keeps the
	// model's value.
	Draft *int `json:"draft,omitempty"`

	// Parallel is the number of parallel slots for this model instead of
	// OLLAMA_NUM_PARALLEL. 0 keeps the server default.
	Parallel int `json:"parallel,omitempty"`

	// CPUMoE keeps the MoE expert weights in system memory (llama.cpp
	// --cpu-moe); MoECacheMiB of GPU memory then caches the experts used
	// most (--moe-cache-mib). Pays off on a GPU smaller than the model; on
	// a machine whose GPU shares the system memory there is nothing to move.
	CPUMoE      bool `json:"cpu_moe,omitempty"`
	MoECacheMiB int  `json:"moe_cache_mib,omitempty"`

	// Tuned records the measurement that chose the profile; empty for a
	// profile set by hand.
	Tuned *TuneRecord `json:"tuned,omitempty"`
}

// TuneRecord is the benchmark result behind a tuning profile. A profile
// measured for another model file, GPU or llama.cpp build is stale: it still
// applies, but `ollama cluster tune` says so.
type TuneRecord struct {
	Digest   string  `json:"digest,omitempty"`    // model manifest digest
	GPU      string  `json:"gpu,omitempty"`       // GPUs of this machine, e.g. "NVIDIA GeForce RTX 4090 Laptop GPU 16.0 GiB"
	Version  string  `json:"version,omitempty"`   // Ollama version that measured it
	LlamaCpp string  `json:"llama_cpp,omitempty"` // llama.cpp build
	Goal     string  `json:"goal,omitempty"`      // what the choice optimised: tg, pp or mix
	TG       float64 `json:"tg,omitempty"`        // generation tok/s with the profile
	PP       float64 `json:"pp,omitempty"`        // prompt processing tok/s with the profile
	BaseTG   float64 `json:"base_tg,omitempty"`   // generation tok/s with the model's own settings
	BasePP   float64 `json:"base_pp,omitempty"`   // prompt processing tok/s with the model's own settings
	// Place is the placement the measurement chose (here, split, tensor or
	// worker), stored as the model's rule in models; empty: the placement
	// the policy and the rules gave the model was best.
	Place string    `json:"place,omitempty"`
	At    time.Time `json:"at,omitzero"`
}

// Empty reports whether the profile changes nothing.
func (t Tuning) Empty() bool {
	return t.Draft == nil && t.Parallel == 0 && !t.CPUMoE && t.MoECacheMiB == 0
}

// Validate checks the values of a profile.
func (t Tuning) Validate() error {
	if t.Draft != nil && (*t.Draft < 0 || *t.Draft > 16) {
		return fmt.Errorf("draft must be between 0 and 16")
	}
	if t.Parallel < 0 || t.Parallel > MaxTuneParallel {
		return fmt.Errorf("parallel must be between 1 and %d", MaxTuneParallel)
	}
	if t.MoECacheMiB < 0 {
		return fmt.Errorf("moe_cache_mib must not be negative")
	}
	if t.MoECacheMiB > 0 && !t.CPUMoE {
		return fmt.Errorf("moe_cache_mib needs cpu_moe: the cache holds experts kept in system memory")
	}
	return nil
}

// String is the profile in the words of `ollama cluster tune`.
func (t Tuning) String() string {
	var parts []string
	if t.Draft != nil {
		parts = append(parts, fmt.Sprintf("draft %d", *t.Draft))
	}
	if t.Parallel > 0 {
		parts = append(parts, fmt.Sprintf("parallel %d", t.Parallel))
	}
	if t.CPUMoE {
		if t.MoECacheMiB > 0 {
			parts = append(parts, fmt.Sprintf("experts in RAM, %d MiB cache on the GPU", t.MoECacheMiB))
		} else {
			parts = append(parts, "experts in RAM")
		}
	}
	if len(parts) == 0 {
		return "model defaults"
	}
	return strings.Join(parts, ", ")
}

// TuningFor returns the tuning profile of a model, matching "name" and
// "name:latest" alike.
func (c *Config) TuningFor(model string) (Tuning, bool) {
	if c == nil || len(c.Tuning) == 0 {
		return Tuning{}, false
	}
	if t, ok := c.Tuning[model]; ok {
		return t, true
	}
	if base, ok := strings.CutSuffix(model, ":latest"); ok {
		t, ok := c.Tuning[base]
		return t, ok
	}
	t, ok := c.Tuning[model+":latest"]
	return t, ok
}

// TuningKey is the key under which a profile of model is stored: an existing
// key for the same model, else the name as given.
func (c *Config) TuningKey(model string) string {
	if c != nil {
		for _, k := range []string{model, strings.TrimSuffix(model, ":latest"), model + ":latest"} {
			if _, ok := c.Tuning[k]; ok {
				return k
			}
		}
	}
	return model
}

// SetTuning stores the profile of model; an empty profile without a
// measurement removes it. A measured profile that changes no setting is kept
// for its record: the measurement chose only the placement, or confirmed the
// model's own settings.
func (c *Config) SetTuning(model string, t Tuning) {
	key := c.TuningKey(model)
	if t.Empty() && t.Tuned == nil {
		delete(c.Tuning, key)
		if len(c.Tuning) == 0 {
			c.Tuning = nil
		}
		return
	}
	if c.Tuning == nil {
		c.Tuning = map[string]Tuning{}
	}
	c.Tuning[key] = t
}

// LoadTuning reads the tuning profile of a model from cluster.json. A missing
// or unreadable file is no profile.
func LoadTuning(model string) (Tuning, bool) {
	cfg, err := LoadConfig()
	if err != nil {
		return Tuning{}, false
	}
	return cfg.TuningFor(model)
}
