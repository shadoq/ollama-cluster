package llm

import (
	"slices"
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
