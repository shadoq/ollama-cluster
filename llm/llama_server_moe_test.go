package llm

import (
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
)

func TestMoEOffload(t *testing.T) {
	gpu := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0"}
	remote := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.0.0.2:50052", Library: "RPC"}, Name: "RPC0"}

	opts := api.DefaultOptions()
	opts.CPUMoE = true
	opts.MoECacheMiB = 9000

	tests := []struct {
		name string
		opts func(api.Options) api.Options
		gpus []ml.DeviceInfo
		want []string
	}{
		{"off by default", func(o api.Options) api.Options { o.CPUMoE, o.MoECacheMiB = false, 0; return o }, []ml.DeviceInfo{gpu}, nil},
		{"experts in RAM with a cache", nil, []ml.DeviceInfo{gpu}, []string{"--cpu-moe", "--moe-cache-mib", "9000"}},
		{"experts in RAM without a cache", func(o api.Options) api.Options { o.MoECacheMiB = 0; return o }, []ml.DeviceInfo{gpu}, []string{"--cpu-moe"}},
		{"ignored for a model on a worker", nil, []ml.DeviceInfo{remote, gpu}, nil},
		{"ignored without a GPU", nil, nil, nil},
		{"ignored for CPU only", func(o api.Options) api.Options { o.NumGPU = 0; return o }, []ml.DeviceInfo{gpu}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			o := opts
			if tt.opts != nil {
				o = tt.opts(o)
			}
			got := appendMoEArgs(nil, moeOffload(o, tt.gpus))
			if !slices.Equal(got, tt.want) {
				t.Fatalf("args = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestIsMoEExpertTensor(t *testing.T) {
	for name, want := range map[string]bool{
		"blk.0.ffn_up_exps.weight":      true,
		"blk.0.ffn_down_exps.weight":    true,
		"blk.0.ffn_gate_up_exps.weight": true,
		"blk.0.ffn_up_shexp.weight":     false,
		"blk.0.ffn_up.weight":           false,
		"per_layer_token_embd.weight":   false,
		"blk.0.ffn_gate_inp.weight":     false,
	} {
		if got := isMoEExpertTensor(name); got != want {
			t.Errorf("isMoEExpertTensor(%q) = %v, want %v", name, got, want)
		}
	}
}

// qwen4 (Qwen4 35B A3B) with --cpu-moe --moe-cache-mib 11000, an MTP draft
// context and the vision projector, as llama-server b12973 logged it, with the
// draft_ prefix of llama/compat/003-draft-compute-logs.patch added. Every
// context logs KV buffers of its own, two per context on one GPU; compute
// buffers are reserved again with the same sizes after warm-up.
var qwen4ExpertsInRAMLog = []string{
	"load_tensors:        CUDA0 model buffer size =  1597.52 MiB",
	"load_tensors:    CUDA_Host model buffer size = 19370.81 MiB",
	"load_tensors:   CPU_Mapped model buffer size = 13428.04 MiB",
	"llama_context: constructing llama_context",
	"llama_context:  CUDA_Host  output buffer size =     0.95 MiB",
	"llama_kv_cache:      CUDA0 KV buffer size =   640.00 MiB",
	"llama_memory_recurrent:      CUDA0 RS buffer size =    66.45 MiB",
	"llama_kv_cache:      CUDA0 KV buffer size =   160.00 MiB",
	"impl:      CUDA0 MoE cache size = 10997.44 MiB for 19098.00 MiB of host experts, 0% of the misses on the CPU",
	"sched_reserve:      CUDA0 compute buffer size =   471.27 MiB",
	"sched_reserve:  CUDA_Host compute buffer size =    28.60 MiB",
	"common_speculative_init_result: creating MTP draft context against the target model 'x'",
	"llama_context: constructing llama_context",
	"llama_context:  CUDA_Host  output buffer size =     0.95 MiB",
	"llama_kv_cache:      CUDA0 KV buffer size =    64.00 MiB",
	"llama_kv_cache:      CUDA0 KV buffer size =    16.00 MiB",
	"draft_sched_reserve:      CUDA0 compute buffer size =   278.01 MiB",
	"draft_sched_reserve:  CUDA_Host compute buffer size =    28.56 MiB",
	"mtmd_context:        CPU compute buffer size =   248.10 MiB",
	"h_nextn_dev_alloc:      CUDA0 h_nextn buffer size =    16.03 MiB",
	"srv          main: model loaded",
	"draft_sched_reserve:      CUDA0 compute buffer size =   278.01 MiB",
	"draft_sched_reserve:  CUDA_Host compute buffer size =    28.56 MiB",
	"sched_reserve:      CUDA0 compute buffer size =   471.27 MiB",
	"sched_reserve:  CUDA_Host compute buffer size =    28.60 MiB",
}

func TestMemoryPartsExpertsInRAM(t *testing.T) {
	runner := &llamaServerRunner{vramByDevice: make(map[string]uint64)}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	// one write with all lines and line by line must agree
	w.Write([]byte(strings.Join(qwen4ExpertsInRAMLog, "\n") + "\n"))

	mib := func(m float64) uint64 { return uint64(m * 1024 * 1024) }
	near := func(got, want uint64) bool { return max(got, want)-min(got, want) <= 8*1024 }

	want := map[[2]string]float64{
		{"CUDA0", MemWeights}:   1597.52,
		{"CUDA0", MemMoECache}:  10997.44,
		{"CUDA0", MemKV}:        640 + 160 + 64 + 16,
		{"CUDA0", MemRecurrent}: 66.45,
		{"CUDA0", MemCompute}:   471.27 + 278.01 + 16.03,
		{"RAM", MemExperts}:     19098,
		{"RAM", MemWeights}:     19370.81 - 19098 + 13428.04,
		{"RAM", MemCompute}:     0.95*2 + 28.60 + 28.56 + 248.10,
	}
	got := map[[2]string]uint64{}
	for _, p := range runner.MemoryParts() {
		got[[2]string{p.Device, p.Kind}] += p.Bytes
		if p.Kind == MemExperts && !p.Pinned {
			t.Errorf("experts in RAM not marked pinned")
		}
	}
	for k, v := range want {
		if !near(got[k], mib(v)) {
			t.Errorf("%s %s = %.2f MiB, want %.2f", k[0], k[1], float64(got[k])/(1<<20), v)
		}
	}
	if len(got) != len(want) {
		t.Errorf("parts %v", got)
	}

	gpu := 1597.52 + 10997.44 + 880 + 66.45 + 765.31
	total, vram := runner.MemorySize()
	if !near(vram, mib(gpu)) {
		t.Errorf("vram = %.2f MiB, want %.2f", float64(vram)/(1<<20), gpu)
	}
	if !near(total, mib(gpu+19370.81+13428.04+0.95*2+28.60+28.56+248.10)) {
		t.Errorf("total = %.2f MiB", float64(total)/(1<<20))
	}
}

func TestMemoryPartsDraftModel(t *testing.T) {
	runner := &llamaServerRunner{vramByDevice: make(map[string]uint64)}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	for _, l := range []string{
		"load_tensors:        CUDA0 model buffer size =  4000.00 MiB",
		"llama_context: constructing llama_context",
		"llama_kv_cache:      CUDA0 KV buffer size =  1000.00 MiB",
		"common_speculative_init_result: loading draft model 'd.gguf'",
		"load_tensors:        CUDA0 model buffer size =   500.00 MiB",
		"llama_context: constructing llama_context",
		"llama_kv_cache:      CUDA0 KV buffer size =   100.00 MiB",
	} {
		w.Write([]byte(l + "\n"))
	}
	_, vram := runner.MemorySize()
	if want := uint64(5600 * 1024 * 1024); vram != want {
		t.Fatalf("vram = %d MiB, want 5600: the draft model must not replace the target", vram>>20)
	}
}
