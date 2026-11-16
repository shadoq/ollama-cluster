//go:build !windows

package clustercmd

import (
	"os"
	"path/filepath"
	"testing"
)

func TestRemoveCommandUsesSudoOnlyWhenNeeded(t *testing.T) {
	if os.Getuid() == 0 {
		t.Skip("root may remove everything")
	}

	// A file the user owns in a directory the user can write to: plain rm,
	// also when Ollama runs in Docker (e.g. a network share that maps every
	// file to the user).
	own := filepath.Join(t.TempDir(), "sha256-"+sha64('a'))
	if err := os.WriteFile(own, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, want := removeCommand([]string{own}), "rm "+own; got != want {
		t.Errorf("own file: %q, want %q", got, want)
	}

	// A directory without write access (like a root-owned one written by
	// Ollama in Docker): sudo for the whole command.
	ro := t.TempDir()
	locked := filepath.Join(ro, "sha256-"+sha64('b'))
	if err := os.WriteFile(locked, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(ro, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chmod(ro, 0o755) })
	if got, want := removeCommand([]string{own, locked}), "sudo rm "+own+" "+locked; got != want {
		t.Errorf("read-only directory: %q, want %q", got, want)
	}
}
