package server

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/llm"
)

// With tensor parallelism the split buffers are logged for Meta() at the
// size each GPU holds; the status lists them for both GPUs.
func TestMemoryPartsTensor(t *testing.T) {
	const mib = 1 << 20
	parts := []llm.MemoryPart{
		{Device: llm.TensorBuffer, GPU: true, Kind: llm.MemWeights, Bytes: 2202 * mib},
		{Device: llm.TensorBuffer, GPU: true, Kind: llm.MemKV, Bytes: 49152 * mib},
		{Device: "RAM", Kind: llm.MemWeights, Bytes: 281 * mib},
	}
	devices := []cluster.DeviceMemory{
		{Name: "CUDA0", Size: 52331 * mib},
		{Name: "RPC0[10.100.48.2:50052]", Remote: true, Size: 52331 * mib},
	}

	got := memoryParts(parts, true, devices)
	want := []cluster.MemoryPart{
		{Device: "CUDA0", GPU: true, Kind: llm.MemWeights, Size: 2202 * mib},
		{Device: "RPC0[10.100.48.2:50052]", GPU: true, Kind: llm.MemWeights, Size: 2202 * mib},
		{Device: "CUDA0", GPU: true, Kind: llm.MemKV, Size: 49152 * mib},
		{Device: "RPC0[10.100.48.2:50052]", GPU: true, Kind: llm.MemKV, Size: 49152 * mib},
		{Device: "RAM", Kind: llm.MemWeights, Size: 281 * mib},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("tensor parts:\n got %v\nwant %v", got, want)
	}

	// without tensor parallelism (or without devices) Meta() is kept
	if got := memoryParts(parts, false, devices); got[0].Device != llm.TensorBuffer || len(got) != 3 {
		t.Fatalf("parts without tensor parallelism changed: %v", got)
	}
}
