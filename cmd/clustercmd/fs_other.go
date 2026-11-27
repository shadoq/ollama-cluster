//go:build !linux

package clustercmd

import "errors"

// diskOf knows only the free space outside Linux.
func diskOf(path string) (diskInfo, bool) {
	free, ok := diskFree(path)
	return diskInfo{Free: free}, ok
}

func readSpeed(string, int64) (float64, error) {
	return 0, errors.New("measured only on Linux")
}
