package clustercmd

import (
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/cluster"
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

func TestTunePlaces(t *testing.T) {
	for _, tt := range []struct {
		name    string
		asked   []string
		workers bool
		fits    bool
		want    []string
	}{
		{"no worker", nil, false, true, nil},
		{"default", nil, true, true, []string{modeHere, modeSplit, modeTensor}},
		{"too large for this machine", nil, true, false, []string{modeSplit, modeTensor}},
		{"asked", []string{modeTensor, modeWorker}, true, true, []string{modeTensor, modeWorker}},
		{"asked here but too large", []string{modeHere, modeTensor}, true, false, []string{modeTensor}},
	} {
		if got := tunePlaces(tt.asked, tt.workers, tt.fits); !slices.Equal(got, tt.want) {
			t.Errorf("%s: %v, want %v", tt.name, got, tt.want)
		}
	}
}

func TestTuneRunRanAt(t *testing.T) {
	for _, tt := range []struct {
		r    tuneRun
		want string
	}{
		{tuneRun{vram: 10}, modeHere},
		{tuneRun{vram: 10, remote: 10}, modeSplit},
		{tuneRun{vram: 10, remote: 10, tensor: true}, modeTensor},
		{tuneRun{remote: 10}, modeWorker},
		{tuneRun{}, modeAuto},
		{tuneRun{tensor: true}, modeAuto},
	} {
		if got := tt.r.ranAt(); got != tt.want {
			t.Errorf("%+v: %s, want %s", tt.r, got, tt.want)
		}
	}
	if !runsHere(modeHere, modeTensor) || !runsHere(modeAuto, modeHere) || runsHere(modeAuto, modeTensor) || runsHere(modeSplit, modeHere) || runsHere(modeAuto, modeAuto) {
		t.Error("runsHere")
	}
}

func TestTuneVariantStringWithPlace(t *testing.T) {
	if s := (tuneVariant{place: modeTensor}).String(); s != "tensor parallel" {
		t.Errorf("place only = %q", s)
	}
	if s := (tuneVariant{place: modeTensor, draftSet: true}).String(); s != "tensor parallel, draft 0" {
		t.Errorf("place and draft = %q", s)
	}
	if (tuneVariant{place: modeHere}).base() {
		t.Error("a placement variant is not the base")
	}
}

func TestPrintMemoryDetail(t *testing.T) {
	const gib = 1 << 30
	st := &cluster.StatusResponse{
		Devices: []cluster.DeviceStatus{{Name: "CUDA0", TotalMemory: 16 * gib}},
		System:  &cluster.RAM{Total: 96 * gib},
		Loaded: []cluster.LoadedModel{{
			Model: "qwen4:latest",
			Memory: []cluster.MemoryPart{
				{Device: "CUDA0", GPU: true, Kind: "weights", Size: 2 * gib},
				{Device: "CUDA0", GPU: true, Kind: "MoE cache", Size: 11 * gib},
				{Device: "CUDA0", GPU: true, Kind: "KV cache", Size: gib},
				{Device: "RAM", Kind: "weights", Pinned: true, Size: gib},
				{Device: "RAM", Kind: "MoE experts", Pinned: true, Size: 19 * gib},
				{Device: "RAM", Kind: "weights", Size: 13 * gib},
			},
		}},
	}
	var b strings.Builder
	printMemoryDetail(&b, st)
	out := b.String()
	for _, want := range []string{
		"MoE cache 11.8 GB",
		"MoE experts 20.4 GB (pinned)",
		"weights 15.0 GB (1.1 GB pinned)",
		"Ollama in total  GPU 15.0 GB (CUDA0 15.0 GB of 17.2 GB), RAM 35.4 GB of 103.1 GB; 1 model(s)",
		"21.5 GB is pinned for the GPU",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in\n%s", want, out)
		}
	}
	if strings.Index(out, "CUDA0") > strings.Index(out, "RAM ") {
		t.Errorf("GPU after RAM:\n%s", out)
	}
}
