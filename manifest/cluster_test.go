package manifest

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/types/model"
)

// a manifest list with a pulled GGUF variant and an MLX variant that was not
// pulled, as qwen3.5 comes from the registry
func writeListWithMissingVariant(t *testing.T) (name model.Name, parent, child, mlx string, weights Layer) {
	t.Helper()
	name = model.ParseName("qwen3.5:27b")
	weights, err := NewLayer(strings.NewReader("weights"), "application/vnd.ollama.image.model")
	if err != nil {
		t.Fatal(err)
	}
	config, err := NewLayer(strings.NewReader(`{"model_type":"test"}`), MediaTypeImageConfig)
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(Manifest{SchemaVersion: 2, Config: config, Layers: []Layer{weights}})
	if err != nil {
		t.Fatal(err)
	}
	if child, err = WriteManifestBlob(data); err != nil {
		t.Fatal(err)
	}
	ggufRef, err := NewManifestReference(child, RunnerLlamaCPP, FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}
	mlx = "sha256:" + strings.Repeat("d", 64)
	mlxRef, err := NewManifestReference(mlx, "mlx", "safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if parent, err = WriteManifestList(name, []Manifest{mlxRef, ggufRef}); err != nil {
		t.Fatal(err)
	}
	return name, NormalizeDigest(parent), NormalizeDigest(child), mlx, weights
}

func TestManifestBlobDigestsForName(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name, parent, child, mlx, weights := writeListWithMissingVariant(t)

	got, err := ManifestBlobDigestsForName(name)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range []string{parent, child, mlx} {
		if !got[d] {
			t.Errorf("%s is a manifest of the list but not reported: %v", d, got)
		}
	}
	if got[NormalizeDigest(weights.Digest)] {
		t.Errorf("the weights are not a manifest: %v", got)
	}

	// every manifest digest is among the referenced ones, so callers can
	// mark them
	refs, err := ReferencedBlobDigestsForName(name)
	if err != nil {
		t.Fatal(err)
	}
	for d := range got {
		if !slices.Contains(refs, d) {
			t.Errorf("%s is not among the referenced digests %v", d, refs)
		}
	}
}

func TestUnreferencedBlobs(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, _, _, _, weights := writeListWithMissingVariant(t)

	blobs, err := BlobsPath("")
	if err != nil {
		t.Fatal(err)
	}
	stray := "sha256:" + strings.Repeat("e", 64)
	for _, f := range []string{
		strings.Replace(stray, ":", "-", 1),
		"sha256-" + strings.Repeat("f", 64) + "-partial", // a download in progress
		"sha256-" + strings.Repeat("f", 64) + ".tmp",
	} {
		if err := os.WriteFile(filepath.Join(blobs, f), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	got, err := UnreferencedBlobs()
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, []string{stray}) {
		t.Fatalf("unreferenced = %v, want only %s (not %s, not partial files)", got, stray, weights.Digest)
	}
}
