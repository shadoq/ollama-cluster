package clustercmd

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
)

// Tuning goals of bench --tune.
const (
	goalTG  = "tg"  // generation speed (chat)
	goalPP  = "pp"  // prompt processing speed (agents with long prompts)
	goalMix = "mix" // both, as the geometric mean
)

// tuneMinGain is the least improvement over the model's own settings for
// which bench --tune proposes a profile; below it the difference is noise.
const tuneMinGain = 0.03

// tunePrompts are the generation prompts of a tuning run: a different
// domain in every run, so a cache of the MoE experts used last cannot replay
// them and flatter the configuration that has one. On a laptop GPU the same
// prompt repeated gave 40 % more tok/s than varied ones.
var tunePrompts = []string{
	"Write a long technical explanation of how a hash map handles collisions, with examples in Go, C and Python.",
	"Napisz po polsku szczegółowy przepis na pierogi ruskie, krok po kroku, z uwagami o cieście.",
	"Prove that the square root of 2 is irrational, then explain the proof to a 12-year-old.",
	"Write a SQL schema for a library with books, members and loans, then five example queries.",
	"Describe the causes and the course of the Thirty Years' War in detail.",
	"Write a short science fiction story about a lighthouse keeper on Europa.",
}

// tuneCacheShares are the MoE expert cache sizes tried, as shares of the GPU
// memory of this machine. On a 16 GB GPU 55 % (9000 MiB) left room for the
// rest of the layers, the KV cache of 32k tokens and the compute buffers.
var tuneCacheShares = []float64{0.40, 0.55, 0.70}

// tuneSettings are the --tune flags.
type tuneSettings struct {
	goal     string
	apply    bool
	yes      bool
	drafts   []int    // draft_num_predict values to try; nil: 0, 1, 2, 4
	caches   []int    // MoE cache sizes in MiB; nil: shares of the GPU memory
	parallel []int    // parallel slots to try; nil: not tuned
	places   []string // placements to try (here, split, tensor, worker); nil: here, split and tensor when a worker is set up
	noPlaces bool     // --tune-places none: keep the placement the policy gives
}

// tuneVariant is one configuration a tuning run measures.
type tuneVariant struct {
	place    string // modeHere, modeSplit, modeTensor, modeWorker; "" (modeAuto): where the policy and the rules put it
	draftSet bool   // false: the model's own draft_num_predict
	draft    int
	cpuMoE   bool
	cacheMiB int
	parallel int // 0: the server default
}

func (v tuneVariant) base() bool { return v == tuneVariant{} }

// placeText names a placement in the table of a tuning run.
func placeText(place string) string {
	switch place {
	case modeHere:
		return "this machine"
	case modeSplit:
		return "split by layers"
	case modeTensor:
		return "tensor parallel"
	case modeWorker:
		return "worker first"
	case modeAuto:
		return "placement not known"
	}
	return place
}

func (v tuneVariant) tuning() cluster.Tuning {
	t := cluster.Tuning{Parallel: v.parallel, CPUMoE: v.cpuMoE, MoECacheMiB: v.cacheMiB}
	if v.draftSet {
		t.Draft = intp(v.draft)
	}
	return t
}

func withDraft(d int) tuneVariant { return tuneVariant{draftSet: true, draft: d} }

func (v tuneVariant) String() string {
	if v.base() {
		return "model defaults"
	}
	t := v.tuning()
	if v.place == "" {
		return t.String()
	}
	if t.Empty() {
		return placeText(v.place)
	}
	return placeText(v.place) + ", " + t.String()
}

// options are the request options that select the variant. The profile of
// the model is lifted for the run, so the base variant needs none.
func (v tuneVariant) options() map[string]any {
	opts := map[string]any{}
	if v.draftSet {
		opts["draft_num_predict"] = v.draft
	}
	if v.cpuMoE {
		opts["cpu_moe"] = true
		if v.cacheMiB > 0 {
			opts["moe_cache_mib"] = v.cacheMiB
		}
	}
	return opts
}

func intp(n int) *int { return &n }

// tuneRun is the measurement of one variant.
type tuneRun struct {
	variant tuneVariant
	err     error
	load    time.Duration
	pp, tg  float64 // means of the warm runs
	ppAll   []float64
	tgAll   []float64
	vram    uint64 // memory of the model on this machine
	remote  uint64 // memory of the model on the worker
	tensor  bool   // it ran with tensor parallelism
}

// ranAt is the placement the run ended up in, modeAuto when it is not known:
// with no memory read on either machine (the status had no entry for the
// model) a run is not taken for one on this machine, or the tuning would skip
// measuring this machine alone and run the drafts wherever the policy puts
// the model.
func (r tuneRun) ranAt() string {
	switch {
	case r.vram == 0 && r.remote == 0:
		return modeAuto
	case r.remote == 0:
		return modeHere
	case r.tensor:
		return modeTensor
	case r.vram == 0:
		return modeWorker
	}
	return modeSplit
}

// runsHere reports whether a variant with placement place keeps the model on
// this machine, given where the model's own settings ran (base).
func runsHere(place, base string) bool {
	return place == modeHere || (place == modeAuto && base == modeHere)
}

func (r tuneRun) score(goal string) float64 {
	switch goal {
	case goalPP:
		return r.pp
	case goalMix:
		return math.Sqrt(r.pp * r.tg)
	}
	return r.tg
}

// tuneModelInfo is what decides the variants worth trying for a model.
type tuneModelInfo struct {
	digest       string
	size         uint64
	draft        bool // MTP layers or a draft model
	defaultDraft int  // the model's draft_num_predict, -1 when it sets none
	moe          bool
	gpuTotal     uint64 // GPU memory of this machine
	gpuName      string
	shared       bool     // the GPU shares the system memory (DGX Spark, Apple, iGPU)
	places       []string // placements to measure; empty without a worker
}

// tunePlaces are the placements a tuning run measures: those asked for, else
// this machine, split by layers and tensor parallel. None without a worker;
// this machine alone not for a model that does not fit here: on a GPU that
// shares the system memory the attempt would starve the whole machine.
func tunePlaces(asked []string, workers bool, fits bool) []string {
	if !workers {
		return nil
	}
	places := asked
	if len(places) == 0 {
		places = []string{modeHere, modeSplit, modeTensor}
	}
	if !fits {
		places = slices.DeleteFunc(slices.Clone(places), func(p string) bool { return p == modeHere })
	}
	return places
}

// setRule gives model the placement rule place until restore is called,
// which puts back the rule it had.
func setRule(ctx context.Context, m *mainOllama, model, place string) (restore func(), err error) {
	cfg := m.config()
	key, prev, had := ruleOf(cfg, model)
	rules := make(map[string]string, len(cfg.Models)+1)
	for k, v := range cfg.Models {
		if k != key {
			rules[k] = v
		}
	}
	rules[key] = place
	cfg.Models = rules
	if err := m.api.saveConfig(ctx, cfg); err != nil {
		return nil, fmt.Errorf("setting the placement rule %s for the run: %w", place, err)
	}
	m.status.Config = *cfg
	return func() {
		cfg := m.config()
		rules := make(map[string]string, len(cfg.Models))
		for k, v := range cfg.Models {
			if k != key {
				rules[k] = v
			}
		}
		if had {
			rules[key] = prev
		}
		cfg.Models = rules
		if err := m.api.saveConfig(context.WithoutCancel(ctx), cfg); err != nil {
			fmt.Fprintf(os.Stderr, "Warning: could not restore the placement rule of %s: %v\n", model, err)
			return
		}
		m.status.Config = *cfg
	}, nil
}

// ruleOf finds the placement rule of model, under "name" or "name:latest".
func ruleOf(cfg *cluster.Config, model string) (key, place string, ok bool) {
	for _, k := range []string{model, strings.TrimSuffix(model, ":latest"), model + ":latest"} {
		if p, ok := cfg.Models[k]; ok {
			return k, p, true
		}
	}
	return model, "", false
}

func tuneInfo(ctx context.Context, m *mainOllama, model string) (tuneModelInfo, error) {
	info := tuneModelInfo{defaultDraft: -1}
	var tags api.ListResponse
	if err := m.api.do(ctx, http.MethodGet, "/api/tags", nil, &tags); err != nil {
		return info, err
	}
	found := false
	for _, t := range tags.Models {
		if sameModel(t.Name, model) {
			info.digest, info.size, found = t.Digest, uint64(t.Size), true
		}
	}
	if !found {
		return info, fmt.Errorf("%s is not installed", model)
	}

	var show api.ShowResponse
	if err := m.api.do(ctx, http.MethodPost, "/api/show", map[string]any{"model": model}, &show); err != nil {
		return info, err
	}
	for k, v := range show.ModelInfo {
		n, ok := v.(float64)
		if !ok || n <= 0 {
			continue
		}
		switch {
		case strings.HasSuffix(k, ".nextn_predict_layers"):
			info.draft = true
		case strings.HasSuffix(k, ".expert_count"):
			info.moe = true
		}
	}
	for _, line := range strings.Split(show.Parameters, "\n") {
		f := strings.Fields(line)
		if len(f) == 2 && f[0] == "draft_num_predict" {
			if n, err := strconv.Atoi(f[1]); err == nil {
				info.defaultDraft = n
				info.draft = info.draft || n > 0
			}
		}
	}

	for _, d := range m.status.Devices {
		if d.Remote || strings.EqualFold(d.Library, "cpu") {
			continue
		}
		info.gpuTotal += d.TotalMemory
		info.shared = info.shared || d.Integrated
		if info.gpuName == "" {
			info.gpuName = d.Description
			if info.gpuName == "" {
				info.gpuName = d.Name
			}
		}
	}
	if info.gpuName != "" {
		info.gpuName = fmt.Sprintf("%s %s", info.gpuName, humanBytes(info.gpuTotal))
	}
	return info, nil
}

// moeWorthTrying reports whether keeping the experts in system memory can
// help: a MoE model larger than a GPU that has memory of its own.
func (i tuneModelInfo) moeWorthTrying() bool {
	return i.moe && !i.shared && i.gpuTotal > 0 && i.size > i.gpuTotal*9/10
}

// cacheSizes are the MoE cache sizes to try, in MiB.
func (i tuneModelInfo) cacheSizes(s tuneSettings) []int {
	if len(s.caches) > 0 {
		return s.caches
	}
	var sizes []int
	for _, share := range tuneCacheShares {
		mib := int(float64(i.gpuTotal)*share) >> 20
		mib = mib / 500 * 500
		if mib > 0 && !slices.Contains(sizes, mib) {
			sizes = append(sizes, mib)
		}
	}
	return sizes
}

func (i tuneModelInfo) drafts(s tuneSettings) []int {
	ds := s.drafts
	if ds == nil {
		ds = []int{0, 1, 2, 4}
	}
	// the model's own value is the base run
	return slices.DeleteFunc(slices.Clone(ds), func(d int) bool { return d == i.defaultDraft })
}

// tuneResult is the outcome of tuning one model.
type tuneResult struct {
	model string
	info  tuneModelInfo
	err   error
	runs  []tuneRun
	best  *tuneRun // nil: the model's own settings are best
	saved bool
}

func (r tuneResult) base() *tuneRun {
	for i := range r.runs {
		if r.runs[i].variant.base() && r.runs[i].err == nil {
			return &r.runs[i]
		}
	}
	return nil
}

// tuneModel searches the run settings of one model: first the number of
// drafts, then, for a MoE model larger than the GPU, the experts in system
// memory with GPU caches of several sizes, then, when asked, the parallel
// slots. Each variant is loaded cold and measured warm with varied prompts.
// The model's profile is lifted for the search and put back unless the best
// variant is saved.
func tuneModel(ctx context.Context, m *mainOllama, model string, s benchSettings, ts tuneSettings, progress io.Writer) (res tuneResult) {
	res.model = model
	info, err := tuneInfo(ctx, m, model)
	if err != nil {
		res.err = err
		return res
	}
	if !ts.noPlaces {
		info.places = tunePlaces(ts.places, len(m.status.Config.ActiveWorkers()) > 0, fitsHere(info.size, freeHere(ctx, m.api)))
	}
	if len(ts.places) > 0 && len(info.places) == 0 {
		fmt.Fprintf(progress, "- placements: not tried, no worker is set up\n")
	}
	res.info = info

	// lift the profile: the base run measures the model's own settings
	prevCfg := m.config()
	prev, hadPrev := prevCfg.TuningFor(model)
	setProfile := func(ctx context.Context, t cluster.Tuning) error {
		cfg := m.config()
		cfg.Tuning = cloneTuning(cfg.Tuning)
		cfg.SetTuning(model, t)
		if err := m.api.saveConfig(ctx, cfg); err != nil {
			return err
		}
		m.status.Config = *cfg
		return nil
	}
	if hadPrev {
		if err := setProfile(ctx, cluster.Tuning{}); err != nil {
			res.err = fmt.Errorf("lifting the tuning profile for the run: %w", err)
			return res
		}
		fmt.Fprintf(progress, "- the profile of %s (%s) is lifted for the run\n", model, prev)
	}
	defer func() {
		if res.saved {
			return
		}
		restore := cluster.Tuning{}
		if hadPrev {
			restore = prev
		}
		if err := setProfile(context.WithoutCancel(ctx), restore); err != nil && hadPrev {
			fmt.Fprintf(progress, "Warning: could not put back the profile of %s: %v\n", model, err)
		}
	}()
	defer unload(context.WithoutCancel(ctx), m.api, model)

	b := &bencher{api: m.api, model: model, ppTokens: s.promptTokens, tgTokens: s.tokens, numCtx: s.numCtx, prompts: tunePrompts}
	measure := func(v tuneVariant) tuneRun {
		run := tuneRun{variant: v}
		if v.parallel > 0 {
			if err := setProfile(ctx, cluster.Tuning{Parallel: v.parallel}); err != nil {
				run.err = err
				return run
			}
			defer func() { _ = setProfile(context.WithoutCancel(ctx), cluster.Tuning{}) }()
		}
		if v.place == modeWorker {
			restore, err := setRule(ctx, m, model, cluster.PlaceWorker)
			if err != nil {
				run.err = err
				return run
			}
			defer restore()
		}
		fmt.Fprintf(progress, "- %s ...\n", v)
		b.extra = v.options()
		unload(ctx, m.api, model)
		cold := b.once(ctx, v.place)
		if cold.err != nil {
			run.err = cold.err
			fmt.Fprintf(progress, "  %s\n", firstLine(cold.err.Error()))
			return run
		}
		run.load = cold.load
		run.vram, run.remote, run.tensor = cold.local, cold.remote, cold.tensor
		for range s.repeat {
			one := b.once(ctx, v.place)
			if one.err != nil {
				run.err = one.err
				fmt.Fprintf(progress, "  %s\n", firstLine(one.err.Error()))
				return run
			}
			run.ppAll = append(run.ppAll, one.pp...)
			run.tgAll = append(run.tgAll, one.tg...)
			if ctx.Err() != nil {
				run.err = ctx.Err()
				return run
			}
		}
		run.pp, _ = meanStd(run.ppAll)
		run.tg, _ = meanStd(run.tgAll)
		fmt.Fprintf(progress, "  pp %.1f, tg %.1f tok/s\n", run.pp, run.tg)
		return run
	}
	add := func(v tuneVariant) *tuneRun {
		for i := range res.runs {
			if res.runs[i].variant == v {
				return &res.runs[i]
			}
		}
		res.runs = append(res.runs, measure(v))
		return &res.runs[len(res.runs)-1]
	}
	bestOf := func(filter func(tuneRun) bool) *tuneRun {
		var best *tuneRun
		for i := range res.runs {
			r := &res.runs[i]
			if r.err != nil || (filter != nil && !filter(*r)) {
				continue
			}
			if best == nil || r.score(ts.goal) > best.score(ts.goal) {
				best = r
			}
		}
		return best
	}

	// 1. the model's own settings, where the policy and the rules put it
	base := add(tuneVariant{})
	if base.err != nil && !info.moeWorthTrying() && len(info.places) == 0 {
		res.err = fmt.Errorf("the model does not run with its own settings: %w", base.err)
		return res
	}
	baseAt := ""
	if base.err == nil {
		baseAt = base.ranAt()
	}

	// 2. the placement: this machine, split by layers, tensor parallel, the
	// worker; the one the model's own settings ran in is not measured again
	place := modeAuto
	if len(info.places) > 0 {
		for _, p := range info.places {
			if p == baseAt || ctx.Err() != nil {
				continue
			}
			add(tuneVariant{place: p})
		}
		if ctx.Err() != nil {
			return res
		}
		if b := bestOf(nil); b != nil {
			place = b.variant.place
		}
		if place != modeAuto {
			fmt.Fprintf(progress, "- the next variants run as %s\n", placeText(place))
		}
	}
	at := func(v tuneVariant) tuneVariant {
		v.place = place
		return v
	}

	// 3. drafts in that placement
	bestDraft := at(tuneVariant{}) // the draft fields of the best variant without experts in RAM
	if info.draft {
		for _, d := range info.drafts(ts) {
			if ctx.Err() != nil {
				return res
			}
			add(at(withDraft(d)))
		}
		if b := bestOf(func(r tuneRun) bool { return !r.variant.cpuMoE && r.variant.parallel == 0 && r.variant.place == place }); b != nil {
			bestDraft = at(tuneVariant{draftSet: b.variant.draftSet, draft: b.variant.draft})
		}
	}

	// 4. experts in system memory with a GPU cache; drafts check guesses
	// with experts that may sit in system memory, so the caches are tried
	// without drafts first, then the best cache with the best draft count.
	// llama-server ignores --cpu-moe for a model split across the worker.
	local := len(m.status.Config.ActiveWorkers()) == 0 || runsHere(place, baseAt)
	if info.moeWorthTrying() && !local {
		fmt.Fprintf(progress, "- experts in RAM: not tried, the model runs across the worker\n")
	} else if info.moeWorthTrying() {
		for _, mib := range info.cacheSizes(ts) {
			if ctx.Err() != nil {
				return res
			}
			v := at(tuneVariant{cpuMoE: true, cacheMiB: mib})
			if info.draft {
				v.draftSet = true // no drafts
			}
			add(v)
		}
		// the best cache with the draft count that won without it, unless
		// that is no drafts, already measured
		if b := bestOf(func(r tuneRun) bool { return r.variant.cpuMoE }); b != nil && info.draft && !(bestDraft.draftSet && bestDraft.draft == 0) {
			v := bestDraft
			v.cpuMoE, v.cacheMiB = true, b.variant.cacheMiB
			add(v)
		}
	} else if info.moe && info.shared {
		fmt.Fprintf(progress, "- experts in RAM: not tried, the GPU shares the system memory\n")
	} else if info.moe {
		fmt.Fprintf(progress, "- experts in RAM: not tried, the model fits on the GPU\n")
	}

	// 5. parallel slots, with the best settings so far
	if len(ts.parallel) > 0 {
		if b := bestOf(nil); b != nil {
			for _, p := range ts.parallel {
				if ctx.Err() != nil {
					return res
				}
				v := b.variant
				v.parallel = p
				add(v)
			}
		}
	}

	best, base := bestOf(nil), res.base()
	switch {
	case best == nil:
		res.err = errors.New("no variant ran")
	case base != nil && best.variant.base():
	case base != nil && best.score(ts.goal) < base.score(ts.goal)*(1+tuneMinGain):
		// within noise of the model's own settings
	default:
		res.best = best
	}
	return res
}

func cloneTuning(in map[string]cluster.Tuning) map[string]cluster.Tuning {
	if in == nil {
		return nil
	}
	out := make(map[string]cluster.Tuning, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

// printTune prints the variants of a tuning run and the choice.
func printTune(w io.Writer, res tuneResult, goal string, ppTokens, tgTokens int) {
	base := res.base()
	label := func(r tuneRun) string {
		if r.variant.base() && r.err == nil && len(res.info.places) > 0 {
			return fmt.Sprintf("%s (%s)", r.variant, placeText(r.ranAt()))
		}
		return r.variant.String()
	}
	width := 0
	for _, r := range res.runs {
		width = max(width, len(label(r)))
	}
	fmt.Fprintf(w, "%-*s %8s %10s %10s %9s  %s\n", width, "", "load", fmt.Sprintf("pp%d", ppTokens), fmt.Sprintf("tg%d", tgTokens), "vs model", "memory")
	for _, r := range res.runs {
		if r.err != nil {
			fmt.Fprintf(w, "%-*s %s\n", width, label(r), firstLine(r.err.Error()))
			continue
		}
		vs := "-"
		if base != nil && base.score(goal) > 0 && !r.variant.base() {
			vs = fmt.Sprintf("%+.0f%%", (r.score(goal)/base.score(goal)-1)*100)
		}
		mark := ""
		if res.best != nil && r.variant == res.best.variant {
			mark = "  <- best"
		}
		mem := humanBytes(r.vram)
		if r.remote > 0 {
			mem += " + " + humanBytes(r.remote) + " worker"
		}
		fmt.Fprintf(w, "%-*s %8s %10.1f %10.1f %9s  %s%s\n", width, label(r), humanDuration(r.load), r.pp, r.tg, vs, mem, mark)
	}
	fmt.Fprintf(w, "tok/s, mean of the warm runs; generation with a different prompt in every run; goal %s\n", goalText(goal))
	switch {
	case res.best == nil && base != nil:
		fmt.Fprintf(w, "The model's own settings are best (no variant gains %d %% or more); no profile needed.\n", int(tuneMinGain*100))
	case res.best != nil && base != nil:
		fmt.Fprintf(w, "Best: %s - tg %.1f vs %.1f, pp %.1f vs %.1f tok/s with the model's own settings.\n", res.best.variant, res.best.tg, base.tg, res.best.pp, base.pp)
	case res.best != nil:
		fmt.Fprintf(w, "Best: %s (the model does not run with its own settings).\n", res.best.variant)
	}
}

func goalText(goal string) string {
	switch goal {
	case goalPP:
		return "pp (prompt processing)"
	case goalMix:
		return "mix (geometric mean of pp and tg)"
	}
	return "tg (generation)"
}

// tuneProfile is the profile that saves the best variant of res.
func tuneProfile(res tuneResult, m *mainOllama, goal string) cluster.Tuning {
	t := res.best.variant.tuning()
	rec := &cluster.TuneRecord{
		Digest:   res.info.digest,
		GPU:      res.info.gpuName,
		Version:  m.status.Version,
		LlamaCpp: m.status.LlamaCpp,
		Goal:     goal,
		TG:       round1(res.best.tg),
		PP:       round1(res.best.pp),
		At:       time.Now().UTC().Truncate(time.Second),
	}
	if base := res.base(); base != nil {
		rec.BaseTG, rec.BasePP = round1(base.tg), round1(base.pp)
	}
	rec.Place = res.best.variant.place
	t.Tuned = rec
	return t
}

func round1(x float64) float64 { return math.Round(x*10) / 10 }

// saveTune stores the best variant of res as the profile of the model, or,
// when the model's own settings won, removes a profile it had.
func saveTune(ctx context.Context, m *mainOllama, res *tuneResult, goal string) error {
	cfg := m.config()
	cfg.Tuning = cloneTuning(cfg.Tuning)
	if res.best == nil {
		cfg.SetTuning(res.model, cluster.Tuning{})
	} else {
		cfg.SetTuning(res.model, tuneProfile(*res, m, goal))
		if p := res.best.variant.place; p != modeAuto {
			key, _, _ := ruleOf(cfg, res.model)
			rules := make(map[string]string, len(cfg.Models)+1)
			for k, v := range cfg.Models {
				if k != key {
					rules[k] = v
				}
			}
			rules[key] = p
			cfg.Models = rules
		}
	}
	if err := cfg.Validate(); err != nil {
		return err
	}
	if err := m.api.saveConfig(ctx, cfg); err != nil {
		return err
	}
	m.status.Config = *cfg
	res.saved = true
	return nil
}

// parseIntList parses a comma separated list of integers of at least min.
func parseIntList(flag, s string, min int) ([]int, error) {
	if s == "" {
		return nil, nil
	}
	var out []int
	for _, f := range strings.Split(s, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || n < min {
			return nil, fmt.Errorf("%s: %q is not a number of at least %d", flag, f, min)
		}
		if !slices.Contains(out, n) {
			out = append(out, n)
		}
	}
	return out, nil
}

// runTune tunes every model of a bench --tune command and saves the choices
// the user accepts.
func runTune(ctx context.Context, m *mainOllama, models []string, s benchSettings, ts tuneSettings, hw string) error {
	var results []tuneResult
	for i, model := range models {
		if len(models) > 1 {
			fmt.Printf("\n[%d/%d] %s\n", i+1, len(models), model)
		}
		res := tuneModel(ctx, m, model, s, ts, os.Stdout)
		fmt.Printf("\n%s - %s, llama.cpp %s\n", model, hw, m.status.LlamaCpp)
		if res.err != nil {
			fmt.Printf("%v\n", res.err)
		} else {
			printTune(os.Stdout, res, ts.goal, s.promptTokens, s.tokens)
			if ctx.Err() == nil {
				decideTune(ctx, m, &res, ts)
			}
		}
		results = append(results, res)
		if ctx.Err() != nil {
			return ctx.Err()
		}
	}
	if len(results) > 1 {
		fmt.Println("\nProfiles")
		for _, r := range results {
			switch {
			case r.err != nil:
				fmt.Printf("  %-30s %s\n", r.model, firstLine(r.err.Error()))
			case r.best == nil:
				fmt.Printf("  %-30s model defaults\n", r.model)
			default:
				state := "not saved"
				if r.saved {
					state = "saved"
				}
				fmt.Printf("  %-30s %s (%s)\n", r.model, r.best.variant, state)
			}
		}
	}
	return nil
}

// decideTune saves the outcome of a tuning run with --apply or when the
// user agrees.
func decideTune(ctx context.Context, m *mainOllama, res *tuneResult, ts tuneSettings) {
	_, had := m.config().TuningFor(res.model)
	if res.best == nil && !had {
		return
	}
	var question string
	if res.best == nil {
		question = fmt.Sprintf("Remove the profile of %s? Its own settings are as fast.", res.model)
	} else {
		question = fmt.Sprintf("Save %q as the profile of %s on this machine?", res.best.variant.String(), res.model)
	}
	if !ts.apply && (ts.yes || !confirm(question, false)) {
		if ts.yes {
			fmt.Println("Not saved (--yes answers only the unload question; save with --apply).")
		}
		return
	}
	if err := saveTune(ctx, m, res, ts.goal); err != nil {
		fmt.Printf("Could not save the profile: %v\n", err)
		return
	}
	if res.best == nil {
		fmt.Printf("Profile of %s removed.\n", res.model)
	} else {
		fmt.Printf("Saved. %s now runs with %s; see 'ollama cluster tune %s'.\n", res.model, res.best.variant, res.model)
	}
}
