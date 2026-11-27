//go:build linux

package clustercmd

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

func TestUnescapeMount(t *testing.T) {
	for in, want := range map[string]string{
		"/mnt/usb-data2":       "/mnt/usb-data2",
		`/mnt/my\040disk`:      "/mnt/my disk",
		`/mnt/tab\011and\134x`: "/mnt/tab\tand\\x",
	} {
		if got := unescapeMount(in); got != want {
			t.Errorf("unescapeMount(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestWithin(t *testing.T) {
	for _, tt := range []struct {
		path, dir string
		want      bool
	}{
		{"/mnt/usb/models", "/mnt/usb", true},
		{"/mnt/usb", "/mnt/usb", true},
		{"/mnt/usb2/models", "/mnt/usb", false},
		{"/anything", "/", true},
	} {
		if got := within(tt.path, tt.dir); got != tt.want {
			t.Errorf("within(%q, %q) = %v", tt.path, tt.dir, got)
		}
	}
}

func TestDiskOf(t *testing.T) {
	d, ok := diskOf(t.TempDir())
	if !ok || d.Total == 0 || d.Free == 0 || d.Mount == "" || d.FS == "" {
		t.Fatalf("diskOf(temp dir) = %+v, %v", d, ok)
	}
	if _, ok := diskOf(filepath.Join(t.TempDir(), "missing")); ok {
		t.Fatal("a missing directory has no disk")
	}
}

func TestReadSpeed(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "model.gguf")
	if err := os.WriteFile(p, make([]byte, 32<<20), 0o644); err != nil {
		t.Fatal(err)
	}
	bps, err := readSpeed(p, 1<<30)
	if err != nil {
		t.Skipf("read speed not measurable here: %v", err) // tmpfs refuses O_DIRECT reads on some kernels
	}
	if bps <= 0 {
		t.Fatalf("speed %v", bps)
	}

	small := filepath.Join(dir, "template")
	if err := os.WriteFile(small, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := readSpeed(small, 1<<30); err == nil {
		t.Fatal("a small file must not give a speed")
	}
	if got := largestFile(dir, 100); got != p {
		t.Fatalf("largestFile = %q, want %q", got, p)
	}
}

func TestProcName(t *testing.T) {
	pid := strconv.Itoa(os.Getpid())
	if procName(pid) == "" {
		t.Fatal("the test process must have a name")
	}
	if procName("999999999") != "" {
		t.Fatal("a missing process has no name")
	}
	if inContainer(pid, "no-such-container-id") || inContainer(pid, "") {
		t.Fatal("inContainer")
	}
}
