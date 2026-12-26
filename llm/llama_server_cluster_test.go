package llm

import (
	"io"
	"slices"
	"testing"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/ml"
)

func TestAppendClusterFitArgs(t *testing.T) {
	local := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0"}
	remote := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]"}

	// no margin: llama-server defaults
	launch := llamaServerLaunchConfig{gpus: []ml.DeviceInfo{local, remote}}
	if got := appendClusterFitArgs([]string{"--rpc", "x"}, launch); len(got) != 2 {
		t.Fatalf("no margin: %v", got)
	}

	// split: worker devices come first in llama-server
	local.ClusterFitMargin = 40 << 30
	launch.gpus = []ml.DeviceInfo{local, remote}
	got := appendClusterFitArgs([]string{"--rpc", "x"}, launch)
	if !slices.Equal(got[2:], []string{"--fit-target", "1024,40960"}) {
		t.Fatalf("split: %v", got)
	}

	// the worker dropped at start: only this machine
	got = appendClusterFitArgs(nil, launch)
	if !slices.Equal(got, []string{"--fit-target", "40960"}) {
		t.Fatalf("worker dropped: %v", got)
	}

	// a margin below the default keeps the default
	local.ClusterFitMargin = 100 << 20
	launch.gpus = []ml.DeviceInfo{local}
	if got = appendClusterFitArgs(nil, launch); !slices.Equal(got, []string{"--fit-target", "1024"}) {
		t.Fatalf("small margin: %v", got)
	}
}

// llama-server numbers only the GPUs of this machine: a worker listed before
// a GPU must not shift the name its buffers are logged under.
func TestDeviceMemoryWithWorker(t *testing.T) {
	const mib = 1 << 20
	remote := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "10.100.48.2:50052/0", Library: cluster.RemoteLibrary}, Name: "RPC0[10.100.48.2:50052]", TotalMemory: 1000 * mib}
	local := ml.DeviceInfo{DeviceID: ml.DeviceID{ID: "GPU-1", Library: "CUDA"}, Name: "CUDA1", TotalMemory: 1000 * mib}

	for _, gpus := range [][]ml.DeviceInfo{{remote, local}, {local, remote}} {
		r := &llamaServerRunner{gpus: gpus, status: NewStatusWriter(io.Discard)}
		w := r.newLoadWriter()
		for _, line := range []string{
			"load_tensors: RPC0[10.100.48.2:50052] model buffer size = 300.00 MiB\n",
			"load_tensors: CUDA0 model buffer size = 200.00 MiB\n",
		} {
			if _, err := w.Write([]byte(line)); err != nil {
				t.Fatal(err)
			}
		}
		for id, want := range map[ml.DeviceID]uint64{remote.DeviceID: 300, local.DeviceID: 200} {
			if got := r.VRAMByGPU(id); got != want*mib {
				t.Errorf("%s first: VRAM on %s = %d MiB, want %d", gpus[0].Name, id.ID, got/mib, want)
			}
		}
		for _, info := range r.GetDeviceInfos(t.Context()) {
			if want := uint64(1000*mib) - r.VRAMByGPU(info.DeviceID); info.FreeMemory != want {
				t.Errorf("%s free = %d MiB, want %d", info.Name, info.FreeMemory/mib, want/mib)
			}
		}
	}
}
