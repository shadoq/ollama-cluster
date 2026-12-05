package clustercmd

import (
	"slices"
	"testing"
)

func TestTuneVariantOptions(t *testing.T) {
	if opts := (tuneVariant{}).options(); len(opts) != 0 {
		t.Fatalf("base variant sends options: %v", opts)
	}
	if !(tuneVariant{}).base() || withDraft(0).base() {
		t.Fatal("base() wrong")
	}
	v := tuneVariant{draftSet: true, draft: 0, cpuMoE: true, cacheMiB: 9000}
	opts := v.options()
	if opts["draft_num_predict"] != 0 || opts["cpu_moe"] != true || opts["moe_cache_mib"] != 9000 {
		t.Fatalf("options = %v", opts)
	}
	tu := v.tuning()
	if tu.Draft == nil || *tu.Draft != 0 || !tu.CPUMoE || tu.MoECacheMiB != 9000 {
		t.Fatalf("tuning = %+v", tu)
	}
	// variants are compared by value, so the same settings are measured once
	if withDraft(2) != withDraft(2) {
		t.Fatal("equal variants differ")
	}
}

func TestTuneModelInfoChoices(t *testing.T) {
	laptop := tuneModelInfo{moe: true, size: 37 << 30, gpuTotal: 16 << 30, defaultDraft: 4, draft: true}
	if !laptop.moeWorthTrying() {
		t.Error("a MoE model larger than the GPU should try experts in RAM")
	}
	if got := laptop.drafts(tuneSettings{}); !slices.Equal(got, []int{0, 1, 2}) {
		t.Errorf("drafts = %v, want 0 1 2 (4 is the model's own, measured as the base)", got)
	}
	if got := laptop.cacheSizes(tuneSettings{}); !slices.Equal(got, []int{6500, 9000, 11000}) {
		t.Errorf("cache sizes = %v", got)
	}
	if got := laptop.cacheSizes(tuneSettings{caches: []int{8000}}); !slices.Equal(got, []int{8000}) {
		t.Errorf("--tune-cache ignored: %v", got)
	}

	dgx := laptop
	dgx.shared, dgx.gpuTotal = true, 128<<30
	if dgx.moeWorthTrying() {
		t.Error("a GPU sharing the system memory has nothing to move")
	}
	small := laptop
	small.size = 8 << 30
	if small.moeWorthTrying() {
		t.Error("a model that fits on the GPU should not try experts in RAM")
	}
	dense := laptop
	dense.moe = false
	if dense.moeWorthTrying() {
		t.Error("a dense model has no experts")
	}
}

func TestTuneScoreAndChoice(t *testing.T) {
	r := tuneRun{pp: 400, tg: 100}
	if r.score(goalTG) != 100 || r.score(goalPP) != 400 || r.score(goalMix) != 200 {
		t.Fatalf("scores %v %v %v", r.score(goalTG), r.score(goalPP), r.score(goalMix))
	}
}

func TestParseIntList(t *testing.T) {
	got, err := parseIntList("--x", "0, 2,2,4", 0)
	if err != nil || !slices.Equal(got, []int{0, 2, 4}) {
		t.Fatalf("got %v, %v", got, err)
	}
	if _, err := parseIntList("--x", "1,a", 0); err == nil {
		t.Fatal("bad number accepted")
	}
	if _, err := parseIntList("--x", "0", 1); err == nil {
		t.Fatal("number below the minimum accepted")
	}
	if got, err := parseIntList("--x", "", 0); err != nil || got != nil {
		t.Fatalf("empty = %v, %v", got, err)
	}
}
