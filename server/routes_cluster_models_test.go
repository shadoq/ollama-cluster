package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func TestClusterModelsMarksDamageAndUnused(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	var s Server
	_, digest := createBinFile(t, nil, []*gguftest.Tensor{
		{Name: "weights", Type: gguf.TensorTypeF32, Shape: []uint64{1024}, WriterTo: bytes.NewReader(make([]byte, 4*1024))},
	})
	if w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Name:     "test",
		Files:    map[string]string{"test.gguf": digest},
		Template: "{{ .Prompt }}",
	}); w.Code != http.StatusOK {
		t.Fatalf("create: %d %s", w.Code, w.Body)
	}

	// the config ends up empty, as after a pull onto a full disk
	mf, err := manifest.ParseNamedManifest(model.ParseName("test"))
	if err != nil {
		t.Fatal(err)
	}
	config, err := manifest.BlobsPath(mf.Config.Digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(config, 0); err != nil {
		t.Fatal(err)
	}
	// and a file no model uses
	blobs, err := manifest.BlobsPath("")
	if err != nil {
		t.Fatal(err)
	}
	stray := "sha256:" + strings.Repeat("e", 64)
	if err := os.WriteFile(filepath.Join(blobs, strings.Replace(stray, ":", "-", 1)), []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}

	r := gin.New()
	r.GET("/api/cluster/models", s.ClusterModelsHandler)
	w := httptest.NewRecorder()
	r.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/api/cluster/models", nil))
	if w.Code != http.StatusOK {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	var resp cluster.ModelsResponse
	if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}

	if !resp.Checked {
		t.Fatal("the server must say it marks manifests and unused files")
	}
	if len(resp.Models) != 1 {
		t.Fatalf("models: %+v", resp.Models)
	}
	var wrong, weights, manifests int
	for _, b := range resp.Models[0].Blobs {
		switch {
		case b.Manifest:
			manifests++
		case cluster.WrongSize(b):
			wrong++
			if !manifest.SameDigest(b.Digest, mf.Config.Digest) || b.Want != mf.Config.Size {
				t.Errorf("wrong size reported for %+v, want the config (%s, %d bytes)", b, mf.Config.Digest, mf.Config.Size)
			}
		case manifest.SameDigest(b.Digest, digest):
			weights++
			if b.Want != b.Size || b.Want == 0 {
				t.Errorf("weights: %+v", b)
			}
		}
	}
	if wrong != 1 || weights != 1 || manifests != 1 {
		t.Fatalf("wrong size %d, weights %d, manifests %d: %+v", wrong, weights, manifests, resp.Models[0].Blobs)
	}
	if len(resp.Unused) != 1 || resp.Unused[0].Digest != stray || resp.Unused[0].Size != 3 {
		t.Fatalf("unused: %+v", resp.Unused)
	}
}
