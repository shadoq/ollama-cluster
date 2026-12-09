package server

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/ml"
)

func TestBalanceToIdleWorker(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "cluster.json")
	t.Setenv("OLLAMA_CLUSTER_CONFIG", cfgPath)
	sys := ml.SystemInfo{TotalMemory: 128 * format.GigaByte, FreeMemory: 60 * format.GigaByte}
	local := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", Integrated: true, TotalMemory: 120 * format.GigaByte, FreeMemory: 60 * format.GigaByte}}
	remote := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 120 * format.GigaByte, FreeMemory: 110 * format.GigaByte}}
	save := func(c cluster.Config) {
		t.Helper()
		if err := c.SaveFile(cfgPath); err != nil {
			t.Fatal(err)
		}
	}
	onWorker := func(gpus []ml.DeviceInfo) bool { return workersOnly(gpus) }
	busyHere := clusterLoad{localBusy: "qwen4:latest"}
	place := func(model string, size uint64, opts api.Options, load clusterLoad) []ml.DeviceInfo {
		t.Helper()
		gpus, _ := placeOnCluster(model, sys, local, remote, size, 0, opts, load, nil)
		return gpus
	}
	opts := api.DefaultOptions()

	save(cluster.Config{Tensor: true, Models: map[string]string{"here-model": cluster.PlaceHere, "pinned": cluster.PlacePin, "splitted": cluster.PlaceSplit}})

	// idle here: the usual placement
	if gpus := place("m", 20*format.GigaByte, opts, clusterLoad{}); onWorker(gpus) {
		t.Fatalf("idle machine: model moved to the worker: %v", gpus)
	}
	if gpus := place("here-model", 20*format.GigaByte, opts, clusterLoad{}); len(gpus) != 1 || cluster.IsRemote(gpus[0]) {
		t.Fatalf("idle machine: here rule not kept: %v", gpus)
	}

	// busy here, idle worker: auto/tensor and here go whole to the worker
	for _, m := range []string{"m", "here-model"} {
		if gpus := place(m, 20*format.GigaByte, opts, busyHere); !onWorker(gpus) || len(gpus) != 1 {
			t.Fatalf("%s: busy machine, idle worker: want the worker alone, got %v", m, gpus)
		}
	}

	var why string
	if gpus, _ := placeOnCluster("here-model", sys, local, remote, 20*format.GigaByte, 0, opts, busyHere, &why); !onWorker(gpus) || !strings.HasPrefix(why, "balancer: qwen4:latest computes here") {
		t.Fatalf("balanced load: %v, why %q", gpus, why)
	}
	if _, _ = placeOnCluster("pinned", sys, local, remote, 20*format.GigaByte, 0, opts, busyHere, &why); why != "placement rule pin" {
		t.Fatalf("pinned: why %q", why)
	}

	// pin and split rules are kept
	if gpus := place("pinned", 20*format.GigaByte, opts, busyHere); len(gpus) != 1 || cluster.IsRemote(gpus[0]) {
		t.Fatalf("pin rule moved: %v", gpus)
	}
	if gpus := place("splitted", 20*format.GigaByte, opts, busyHere); onWorker(gpus) {
		t.Fatalf("split rule moved to the worker alone: %v", gpus)
	}

	// the worker computes too, does not fit the model, or the size is unknown
	if gpus := place("here-model", 20*format.GigaByte, opts, clusterLoad{localBusy: "a", workerBusy: "b"}); onWorker(gpus) {
		t.Fatalf("busy worker used: %v", gpus)
	}
	if gpus := place("here-model", 105*format.GigaByte, opts, busyHere); onWorker(gpus) {
		t.Fatalf("model larger than the worker moved there: %v", gpus)
	}
	if gpus := place("here-model", 0, opts, busyHere); onWorker(gpus) {
		t.Fatalf("model of unknown size moved: %v", gpus)
	}
	noSlot := []ml.DeviceInfo{remote[0]}
	noSlot[0].FreeMemory = 0
	if gpus, _ := placeOnCluster("here-model", sys, local, noSlot, 20*format.GigaByte, 0, opts, busyHere, nil); onWorker(gpus) {
		t.Fatalf("worker without a free slot used: %v", gpus)
	}

	// request options win
	no, yes := false, true
	o := opts
	o.ClusterSplit = &no
	if gpus := place("m", 20*format.GigaByte, o, busyHere); onWorker(gpus) {
		t.Fatalf("cluster_split=false moved: %v", gpus)
	}
	o = opts
	o.ClusterTensor = &yes
	if gpus := place("m", 20*format.GigaByte, o, busyHere); onWorker(gpus) {
		t.Fatalf("cluster_tensor=true moved: %v", gpus)
	}

	// switched off
	save(cluster.Config{Balance: &no, Models: map[string]string{"here-model": cluster.PlaceHere}})
	if gpus := place("here-model", 20*format.GigaByte, opts, busyHere); onWorker(gpus) {
		t.Fatalf("balance off: model moved: %v", gpus)
	}
}

func TestClusterLoadLocked(t *testing.T) {
	ref := func(key string, n uint, gpus ...ml.DeviceID) *runnerRef {
		return &runnerRef{modelKey: key, refCount: n, gpus: gpus}
	}
	here := ml.DeviceID{ID: "0", Library: "CUDA"}
	worker := ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}

	s := &Scheduler{loaded: map[string]*runnerRef{
		"idle":   ref("idle", 0, here),
		"active": ref("active", 1, here),
	}}
	if load := s.clusterLoadLocked(); load.localBusy != "active" || load.workerBusy != "" {
		t.Fatalf("load = %+v", load)
	}

	s.loaded = map[string]*runnerRef{"w": ref("w", 2, worker), "i": ref("i", 0, here)}
	if load := s.clusterLoadLocked(); load.localBusy != "" || load.workerBusy != "w" {
		t.Fatalf("load = %+v", load)
	}

	s.loaded = map[string]*runnerRef{"t": ref("t", 1, here, worker)}
	if load := s.clusterLoadLocked(); load.localBusy != "t" || load.workerBusy != "t" {
		t.Fatalf("tensor model: load = %+v", load)
	}
}

func TestPlacementName(t *testing.T) {
	here := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}}
	worker := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "w", Library: cluster.RemoteLibrary}}
	on := true
	var tensor api.Options
	tensor.ClusterTensor = &on
	for _, c := range []struct {
		gpus []ml.DeviceInfo
		opts api.Options
		want string
	}{
		{nil, api.Options{}, "cpu"},
		{[]ml.DeviceInfo{here}, api.Options{}, "here"},
		{[]ml.DeviceInfo{worker}, api.Options{}, "worker"},
		{[]ml.DeviceInfo{here, worker}, api.Options{}, "split"},
		{[]ml.DeviceInfo{here, worker}, tensor, "tensor"},
	} {
		if got := placementName(c.gpus, c.opts); got != c.want {
			t.Errorf("placementName(%v) = %s, want %s", c.gpus, got, c.want)
		}
	}
}
