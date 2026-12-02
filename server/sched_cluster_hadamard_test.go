package server

import (
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
)

func TestPlacementOptionsHadamard(t *testing.T) {
	read := func(t *testing.T, kv map[string]any) *gguf.Model {
		t.Helper()
		path, _ := createBinFile(t, kv, nil)
		f, err := gguf.ReadModel(path, 1024)
		if err != nil {
			t.Fatal(err)
		}
		return f
	}
	plain := read(t, map[string]any{"general.architecture": "qwen4exp"})
	folded := read(t, map[string]any{"general.architecture": "qwen4exp", "prism.hadamard.version": uint32(1)})
	on, off := true, false

	for _, tt := range []struct {
		name   string
		f      *gguf.Model
		tensor *bool
		want   *bool
	}{
		{"plain model keeps the default", plain, nil, nil},
		{"folded model turns tensor parallelism off", folded, nil, &off},
		{"folded model keeps an explicit request", folded, &on, &on},
		{"folded model keeps an explicit off", folded, &off, &off},
		{"no metadata keeps the default", nil, nil, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			opts := api.DefaultOptions()
			opts.ClusterTensor = tt.tensor
			got := placementOptions("m", tt.f, opts).ClusterTensor
			if (got == nil) != (tt.want == nil) || (got != nil && *got != *tt.want) {
				t.Fatalf("ClusterTensor = %v, want %v", got, tt.want)
			}
		})
	}
}
