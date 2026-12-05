package server

import (
	"os"
	"path/filepath"
	"testing"
)

// withClusterConfig points the server at a cluster.json with the given content.
func withClusterConfig(t *testing.T, content string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "cluster.json")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OLLAMA_CLUSTER_CONFIG", path)
}

func TestModelOptionsTuningProfile(t *testing.T) {
	withClusterConfig(t, `{"tuning":{"qwen4":{"draft":0,"cpu_moe":true,"moe_cache_mib":9000,"parallel":1}}}`)

	// the model's own draft_num_predict 4, as qwen4 from the library sets it
	model := &Model{ShortName: "qwen4:latest", Options: map[string]any{"draft_num_predict": float64(4)}}

	opts, err := (&Server{}).modelOptions(model, nil)
	if err != nil {
		t.Fatal(err)
	}
	if opts.DraftNumPredict != 0 || !opts.CPUMoE || opts.MoECacheMiB != 9000 {
		t.Fatalf("profile not applied: draft %d, cpu_moe %v, cache %d", opts.DraftNumPredict, opts.CPUMoE, opts.MoECacheMiB)
	}

	// the request still wins over the profile
	opts, err = (&Server{}).modelOptions(model, map[string]any{"draft_num_predict": float64(2), "cpu_moe": false})
	if err != nil {
		t.Fatal(err)
	}
	if opts.DraftNumPredict != 2 || opts.CPUMoE {
		t.Fatalf("request did not override the profile: draft %d, cpu_moe %v", opts.DraftNumPredict, opts.CPUMoE)
	}

	// another model keeps its own settings
	other := &Model{ShortName: "gemma3:4b", Options: map[string]any{"draft_num_predict": float64(4)}}
	opts, err = (&Server{}).modelOptions(other, nil)
	if err != nil {
		t.Fatal(err)
	}
	if opts.DraftNumPredict != 4 || opts.CPUMoE {
		t.Fatalf("profile leaked to another model: draft %d, cpu_moe %v", opts.DraftNumPredict, opts.CPUMoE)
	}
}

func TestModelOptionsTuningDraftEnablesEmbeddedDraft(t *testing.T) {
	// a profile with drafts turns on MTP for a model that sets no draft count
	withClusterConfig(t, `{"tuning":{"mtp-model":{"draft":2}}}`)
	opts, err := (&Server{}).modelOptions(&Model{ShortName: "mtp-model:latest"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if opts.DraftNumPredict != 2 {
		t.Fatalf("DraftNumPredict = %d, want 2", opts.DraftNumPredict)
	}
}

func TestTunedParallel(t *testing.T) {
	withClusterConfig(t, `{"tuning":{"qwen4":{"parallel":1},"other":{"draft":0}}}`)
	for _, tt := range []struct {
		model string
		want  int
	}{
		{"qwen4:latest", 1},
		{"other:latest", 6},
		{"missing", 6},
		{"", 6},
	} {
		if got := tunedParallel(tt.model, 6); got != tt.want {
			t.Errorf("tunedParallel(%q) = %d, want %d", tt.model, got, tt.want)
		}
	}
}
