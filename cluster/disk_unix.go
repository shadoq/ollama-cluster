//go:build !windows

package cluster

import "syscall"

// DiskUsage returns the free (for unprivileged users) and total bytes of
// the filesystem holding path.
func DiskUsage(path string) (free, total uint64, ok bool) {
	var s syscall.Statfs_t
	if err := syscall.Statfs(path, &s); err != nil {
		return 0, 0, false
	}
	return uint64(s.Bavail) * uint64(s.Bsize), uint64(s.Blocks) * uint64(s.Bsize), true //nolint:unconvert // types differ per OS
}
