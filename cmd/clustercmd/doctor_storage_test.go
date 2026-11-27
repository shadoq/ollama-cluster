package clustercmd

import (
	"testing"

	"github.com/ollama/ollama/cluster"
)

func TestModelsInStore(t *testing.T) {
	const big = cluster.MinMoveSize
	files := cluster.ModelsResponse{Models: []cluster.ModelFiles{
		{Model: "small", Blobs: []cluster.BlobFile{
			{Digest: "sha256:a", Size: 2 * big, OK: true},
			{Digest: "sha256:t", Size: 100, OK: true}, // template: not data
		}},
		{Model: "large", Blobs: []cluster.BlobFile{
			{Digest: "sha256:b", Size: 5 * big, OK: true},
			{Digest: "sha256:c", Size: 3 * big, OK: true, Target: "/mnt/usb/ollama/blobs/sha256-c"}, // moved
			{Digest: "sha256:m"}, // manifest without a blob
		}},
		{Model: "large-copy", Blobs: []cluster.BlobFile{
			{Digest: "sha256:b", Size: 5 * big, OK: true}, // shared with large
		}},
		{Model: "moved", Blobs: []cluster.BlobFile{
			{Digest: "sha256:d", Size: 9 * big, OK: true, Target: "/mnt/usb/ollama/blobs/sha256-d"},
		}},
	}}
	got := modelsInStore(files)
	want := []storeModel{{"large", 5 * big}, {"small", 2 * big}}
	if len(got) != len(want) {
		t.Fatalf("got %+v, want %+v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got %+v, want %+v", got, want)
		}
	}
}

func TestDiskInfoLabel(t *testing.T) {
	for _, tt := range []struct {
		d    diskInfo
		want string
	}{
		{diskInfo{Kind: "NVMe", FS: "ext4"}, "NVMe, ext4"},
		{diskInfo{Kind: "USB 20 Gb/s MZVL22T0", FS: "ext4", Removable: true}, "USB 20 Gb/s MZVL22T0, ext4"},
		{diskInfo{Kind: "SMB", FS: "cifs", Source: "//nas/share", Network: true}, "SMB, //nas/share"},
		{diskInfo{}, ""},
	} {
		if got := tt.d.label(); got != tt.want {
			t.Errorf("%+v: label %q, want %q", tt.d, got, tt.want)
		}
	}

	d := diskInfo{Total: 1000, Free: 60}
	if got := d.usedPercent(); got != 94 {
		t.Errorf("used %d%%, want 94%%", got)
	}
	a := diskInfo{Mount: "/", Source: "/dev/nvme0n1p2"}
	if !a.sameDiskAs(diskInfo{Mount: "/", Source: "/dev/nvme0n1p2"}) || a.sameDiskAs(diskInfo{Mount: "/mnt/usb", Source: "/dev/sdb1"}) || (diskInfo{}).sameDiskAs(diskInfo{}) {
		t.Error("sameDiskAs")
	}
}

func TestWrongSize(t *testing.T) {
	for _, tt := range []struct {
		b    cluster.BlobFile
		want bool
	}{
		{cluster.BlobFile{Size: 0, Want: 487, OK: true}, true}, // empty config after a full disk
		{cluster.BlobFile{Size: 487, Want: 487, OK: true}, false},
		{cluster.BlobFile{Size: 487, OK: true}, false},            // the manifest gives no size
		{cluster.BlobFile{Size: 542, Want: 539, OK: true}, false}, // a registry config larger than its manifest says
		{cluster.BlobFile{Want: 487}, false},                      // missing: reported by NotStored
	} {
		if got := cluster.WrongSize(tt.b); got != tt.want {
			t.Errorf("%+v: WrongSize %v, want %v", tt.b, got, tt.want)
		}
	}
}

func TestHasOption(t *testing.T) {
	opts := "defaults,nofail,x-systemd.automount"
	if !hasOption(opts, "nofail") || !hasOption(opts, "x-systemd.automount") || hasOption(opts, "fail") || hasOption("", "nofail") {
		t.Error("hasOption")
	}
}
