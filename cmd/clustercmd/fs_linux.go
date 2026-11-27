//go:build linux

package clustercmd

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"golang.org/x/sys/unix"
)

// diskOf describes the filesystem that holds path: its size, the mount it
// belongs to (from /proc/self/mountinfo), what kind of disk is behind it
// (from /sys/class/block) and its options in /etc/fstab.
func diskOf(path string) (diskInfo, bool) {
	var s syscall.Statfs_t
	if err := syscall.Statfs(path, &s); err != nil {
		return diskInfo{}, false
	}
	d := diskInfo{
		Total: uint64(s.Blocks) * uint64(s.Bsize), //nolint:unconvert
		Free:  uint64(s.Bavail) * uint64(s.Bsize), //nolint:unconvert
	}
	real, err := filepath.EvalSymlinks(path)
	if err != nil {
		real = path
	}
	d.Mount, d.FS, d.Source = mountOf(real)
	d.Options = fstabOptions(d.Mount)

	switch {
	case strings.HasPrefix(d.FS, "nfs"):
		d.Network, d.Kind = true, "NFS"
	case d.FS == "cifs" || strings.HasPrefix(d.FS, "smb"):
		d.Network, d.Kind = true, "SMB"
	case strings.HasPrefix(d.FS, "fuse.sshfs"):
		d.Network, d.Kind = true, "SSHFS"
	case strings.HasPrefix(d.Source, "/dev/"):
		d.Kind, d.Removable = blockKind(d.Source)
	}
	return d, true
}

// mountOf returns the mount point, filesystem type and source of the mount
// that holds path. With systemd automount a path has an autofs entry and,
// once mounted, the real one on top; the real one wins.
func mountOf(path string) (mount, fs, source string) {
	f, err := os.Open("/proc/self/mountinfo")
	if err != nil {
		return "", "", ""
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64<<10), 1<<20)
	for sc.Scan() {
		// 36 35 98:0 /mnt1 /mnt/parent rw,noatime master:1 - ext3 /dev/root rw
		pre, post, ok := strings.Cut(sc.Text(), " - ")
		if !ok {
			continue
		}
		pf, qf := strings.Fields(pre), strings.Fields(post)
		if len(pf) < 5 || len(qf) < 2 {
			continue
		}
		mp := unescapeMount(pf[4])
		if !within(path, mp) || len(mp) < len(mount) || (len(mp) == len(mount) && qf[0] == "autofs") {
			continue
		}
		mount, fs, source = mp, qf[0], qf[1]
	}
	return mount, fs, source
}

// unescapeMount undoes the octal escapes of mountinfo (\040 for a space).
func unescapeMount(s string) string {
	if !strings.Contains(s, `\`) {
		return s
	}
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] == '\\' && i+3 < len(s) {
			if n, err := strconv.ParseUint(s[i+1:i+4], 8, 8); err == nil {
				b.WriteByte(byte(n))
				i += 3
				continue
			}
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

// fstabOptions returns the options of the /etc/fstab entry for a mount point.
func fstabOptions(mount string) string {
	if mount == "" {
		return ""
	}
	data, err := os.ReadFile("/etc/fstab")
	if err != nil {
		return ""
	}
	for _, line := range strings.Split(string(data), "\n") {
		f := strings.Fields(line)
		if len(f) >= 4 && !strings.HasPrefix(f[0], "#") && unescapeMount(f[1]) == mount {
			return f[3]
		}
	}
	return ""
}

// blockKind names the disk behind a block device: "NVMe", "SSD", "HDD" or
// "USB" with the link speed, and the model of the disk.
func blockKind(dev string) (kind string, removable bool) {
	if p, err := filepath.EvalSymlinks(dev); err == nil {
		dev = p
	}
	name := filepath.Base(dev)
	sys, err := filepath.EvalSymlinks(filepath.Join("/sys/class/block", name))
	if err != nil {
		return "", false
	}
	if _, err := os.Stat(filepath.Join(sys, "partition")); err == nil {
		sys = filepath.Dir(sys)
	}
	disk := filepath.Base(sys)
	model := strings.TrimSpace(readSys(filepath.Join(sys, "device", "model")))

	switch {
	case strings.Contains(sys, "/usb"):
		kind, removable = "USB", true
		for dir := filepath.Dir(sys); strings.Contains(dir, "/usb"); dir = filepath.Dir(dir) {
			if v := strings.TrimSpace(readSys(filepath.Join(dir, "speed"))); v != "" && fileExists(filepath.Join(dir, "idVendor")) {
				if mbps, err := strconv.Atoi(v); err == nil {
					kind += " " + linkSpeed(mbps)
				}
				break
			}
		}
	case strings.HasPrefix(disk, "nvme"):
		kind = "NVMe"
	case strings.HasPrefix(disk, "mmcblk"):
		kind, removable = "SD/eMMC", true
	case strings.TrimSpace(readSys(filepath.Join(sys, "queue", "rotational"))) == "1":
		kind = "HDD"
	default:
		kind = "SSD"
	}
	if model != "" && !strings.HasPrefix(disk, "nvme") {
		kind += " " + model
	}
	return kind, removable
}

func linkSpeed(mbps int) string {
	if mbps >= 1000 {
		return strconv.FormatFloat(float64(mbps)/1000, 'f', -1, 64) + " Gb/s"
	}
	return strconv.Itoa(mbps) + " Mb/s"
}

func readSys(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return string(b)
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// readSpeed reads up to limit bytes of a file past the page cache (O_DIRECT)
// for at most two seconds and returns the speed in bytes per second.
func readSpeed(path string, limit int64) (float64, error) {
	const chunk = 16 << 20
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_DIRECT, 0)
	direct := err == nil
	if !direct {
		// some network filesystems refuse O_DIRECT; drop the cached pages
		// instead so the read goes to the disk
		if f, err = os.Open(path); err != nil {
			return 0, err
		}
		_ = unix.Fadvise(int(f.Fd()), 0, 0, unix.FADV_DONTNEED)
	}
	defer f.Close()

	// O_DIRECT needs an aligned buffer; an anonymous mapping is page aligned
	buf, err := unix.Mmap(-1, 0, chunk, unix.PROT_READ|unix.PROT_WRITE, unix.MAP_ANON|unix.MAP_PRIVATE)
	if err != nil {
		return 0, err
	}
	defer unix.Munmap(buf) //nolint:errcheck

	start := time.Now()
	var n int64
	for n < limit && time.Since(start) < 2*time.Second {
		k, err := f.Read(buf)
		n += int64(k)
		if errors.Is(err, io.EOF) || k == 0 {
			break
		}
		if err != nil {
			return 0, fmt.Errorf("read %s: %w", path, err)
		}
	}
	if n < chunk {
		return 0, fmt.Errorf("%s is too small to measure", path)
	}
	return float64(n) / time.Since(start).Seconds(), nil
}
