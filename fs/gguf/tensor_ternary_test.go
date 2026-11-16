package gguf

import "testing"

// Ternary (BitNet b1.58) GGUF files store their weights as TQ1_0 or TQ2_0. Without a size for these types the
// reader cannot compute a tensor's byte range and rejects the whole file before llama.cpp sees it.
func TestTernaryTypesHaveGGMLBlockSizes(t *testing.T) {
	cases := []struct {
		name      string
		tt        TensorType
		typeSize  int64
		blockSize int64
	}{
		// block_tq2_0: 256 values at 2 bits (64 bytes) + an fp16 scale
		{"TQ2_0", tensorTypeTQ2_0, 66, 256},
		// block_tq1_0: 240 values at base 3 in 48 bytes, 16 values in 4 bytes, + an fp16 scale
		{"TQ1_0", tensorTypeTQ1_0, 54, 256},
	}
	for _, c := range cases {
		if got := c.tt.typeSize(); got != c.typeSize {
			t.Errorf("%s typeSize = %d, want %d", c.name, got, c.typeSize)
		}
		if got := c.tt.blockSize(); got != c.blockSize {
			t.Errorf("%s blockSize = %d, want %d", c.name, got, c.blockSize)
		}
	}
	// A 2048 x 2048 ternary matrix: 4194304 values in 16384 blocks of 66 bytes.
	tensor := TensorInfo{Type: tensorTypeTQ2_0, Shape: []uint64{2048, 2048}}
	if got := tensor.NumBytes(); got != 16384*66 {
		t.Errorf("TQ2_0 2048x2048 NumBytes = %d, want %d", got, 16384*66)
	}
}
