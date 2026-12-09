package cluster

import "golang.org/x/sys/windows"

// DiskUsage returns the free (for this user) and total bytes of the disk
// holding path.
func DiskUsage(path string) (free, total uint64, ok bool) {
	p, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return 0, 0, false
	}
	if err := windows.GetDiskFreeSpaceEx(p, &free, &total, nil); err != nil {
		return 0, 0, false
	}
	return free, total, true
}
