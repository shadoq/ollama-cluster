//go:build !windows

package clustercmd

import (
	"os"
	"path/filepath"
	"syscall"

	"golang.org/x/sys/unix"
)

func diskFree(path string) (uint64, bool) {
	var s syscall.Statfs_t
	if err := syscall.Statfs(path, &s); err != nil {
		return 0, false
	}
	return uint64(s.Bavail) * uint64(s.Bsize), true //nolint:unconvert // types differ per OS
}

// sameDisk reports whether two existing paths are on one filesystem, so a
// file can be moved between them with a rename.
func sameDisk(a, b string) bool {
	fa, err := os.Stat(a)
	if err != nil {
		return false
	}
	fb, err := os.Stat(b)
	if err != nil {
		return false
	}
	sa, ok1 := fa.Sys().(*syscall.Stat_t)
	sb, ok2 := fb.Sys().(*syscall.Stat_t)
	return ok1 && ok2 && uint64(sa.Dev) == uint64(sb.Dev) //nolint:unconvert
}

// canRemove reports whether the current user may delete the file: removing
// needs write access to its directory and, when the directory is sticky,
// ownership of the file (or of the directory).
func canRemove(path string) bool {
	dir := filepath.Dir(path)
	if unix.Access(dir, unix.W_OK|unix.X_OK) != nil {
		return false
	}
	di, err := os.Stat(dir)
	if err != nil {
		return false
	}
	if di.Mode()&os.ModeSticky == 0 {
		return true
	}
	uid := os.Getuid()
	if uid == 0 {
		return true
	}
	if fu, _, ok := fileOwner(path); ok && fu == uid {
		return true
	}
	du, _, ok := fileOwner(dir)
	return ok && du == uid
}

func fileOwner(path string) (uid, gid int, ok bool) {
	fi, err := os.Stat(path)
	if err != nil {
		return 0, 0, false
	}
	st, ok := fi.Sys().(*syscall.Stat_t)
	if !ok {
		return 0, 0, false
	}
	return int(st.Uid), int(st.Gid), true
}
