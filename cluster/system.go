package cluster

import (
	"context"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// GPUStats is the load of the GPUs of one machine, read with nvidia-smi.
// With several GPUs the utilisation is the average and power the sum.
type GPUStats struct {
	Util        float64 `json:"util"`
	Temperature float64 `json:"temperature,omitempty"`
	Power       float64 `json:"power,omitempty"`
}

// SystemMemory returns total and available memory from /proc/meminfo. On
// unified-memory machines (DGX Spark) this is also the GPU memory.
func SystemMemory() (total, available uint64, ok bool) {
	data, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, 0, false
	}
	for _, line := range strings.Split(string(data), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		v, err := strconv.ParseUint(fields[1], 10, 64)
		if err != nil {
			continue
		}
		switch fields[0] {
		case "MemTotal:":
			total = v << 10
		case "MemAvailable:":
			available = v << 10
		}
	}
	return total, available, total > 0
}

var (
	gpuMu   sync.Mutex
	gpuAt   time.Time
	gpuLast *GPUStats
)

// ReadGPU returns the GPU load, at most one nvidia-smi call every 3 seconds.
// It returns nil when nvidia-smi is not available.
func ReadGPU(ctx context.Context) *GPUStats {
	gpuMu.Lock()
	defer gpuMu.Unlock()
	if time.Since(gpuAt) < 3*time.Second {
		return gpuLast
	}
	gpuAt = time.Now()

	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits").Output()
	if err != nil {
		gpuLast = nil
		return nil
	}
	gpuLast = parseGPU(string(out))
	return gpuLast
}

func parseGPU(out string) *GPUStats {
	var s GPUStats
	n := 0
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		f := strings.Split(line, ",")
		if len(f) < 3 {
			continue
		}
		util, err := strconv.ParseFloat(strings.TrimSpace(f[0]), 64)
		if err != nil {
			continue
		}
		n++
		s.Util += util
		if t, err := strconv.ParseFloat(strings.TrimSpace(f[1]), 64); err == nil {
			s.Temperature = max(s.Temperature, t)
		}
		if p, err := strconv.ParseFloat(strings.TrimSpace(f[2]), 64); err == nil {
			s.Power += p
		}
	}
	if n == 0 {
		return nil
	}
	s.Util /= float64(n)
	return &s
}

var (
	cpuMu             sync.Mutex
	cpuIdle, cpuTotal uint64
	cpuLast           = -1.0
	cpuAt             time.Time
)

// ReadCPU returns the CPU load of the machine in percent since the previous
// call (at most one reading a second), -1 when /proc/stat is not readable
// or on the first call.
func ReadCPU() float64 {
	cpuMu.Lock()
	defer cpuMu.Unlock()
	if time.Since(cpuAt) < time.Second {
		return cpuLast
	}
	data, err := os.ReadFile("/proc/stat")
	if err != nil {
		return -1
	}
	idle, total, ok := parseCPU(string(data))
	if !ok {
		return -1
	}
	if cpuTotal > 0 && total > cpuTotal {
		dt, di := total-cpuTotal, idle-min(idle, cpuIdle)
		cpuLast = 100 * float64(dt-min(di, dt)) / float64(dt)
	}
	cpuIdle, cpuTotal, cpuAt = idle, total, time.Now()
	return cpuLast
}

// parseCPU reads the idle (idle + iowait) and total jiffies of the "cpu"
// line of /proc/stat.
func parseCPU(stat string) (idle, total uint64, ok bool) {
	for _, line := range strings.Split(stat, "\n") {
		f := strings.Fields(line)
		if len(f) < 5 || f[0] != "cpu" {
			continue
		}
		for i, v := range f[1:] {
			n, err := strconv.ParseUint(v, 10, 64)
			if err != nil {
				return 0, 0, false
			}
			// guest and guest_nice are already counted in user and nice
			if i < 8 {
				total += n
			}
			if i == 3 || i == 4 {
				idle += n
			}
		}
		return idle, total, true
	}
	return 0, 0, false
}

// LinkCounters returns the bytes received and sent on the network
// interface that has the address addr (the direct link to the workers). It
// takes the larger of the kernel counters and the RDMA port counters of
// the same interface, since RDMA traffic bypasses the kernel counters.
func LinkCounters(addr string) (rx, tx uint64, ok bool) {
	iface := interfaceWithAddr(addr)
	if iface == "" {
		return 0, 0, false
	}
	read := func(p string) uint64 {
		b, err := os.ReadFile(p)
		if err != nil {
			return 0
		}
		n, _ := strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64)
		return n
	}
	stats := "/sys/class/net/" + iface + "/statistics/"
	rx, tx = read(stats+"rx_bytes"), read(stats+"tx_bytes")
	ok = rx > 0 || tx > 0

	// RDMA ports of this interface count 4-byte words
	ports, _ := filepath.Glob("/sys/class/infiniband/*/ports/*/gid_attrs/ndevs/*")
	seen := map[string]bool{}
	var irx, itx uint64
	for _, p := range ports {
		if strings.TrimSpace(string(must(os.ReadFile(p)))) != iface {
			continue
		}
		port := filepath.Dir(filepath.Dir(filepath.Dir(p)))
		if seen[port] {
			continue
		}
		seen[port] = true
		irx += 4 * read(port+"/counters/port_rcv_data")
		itx += 4 * read(port+"/counters/port_xmit_data")
	}
	// one of them carries the traffic (RDMA or TCP); depending on the
	// driver the port counters include the kernel traffic too, so adding
	// them could count it twice
	if irx+itx > 0 {
		ok = true
		rx, tx = max(rx, irx), max(tx, itx)
	}
	return rx, tx, ok
}

func must(b []byte, _ error) []byte { return b }

// interfaceWithAddr is the name of the network interface with the IP
// address addr, "" when there is none.
func interfaceWithAddr(addr string) string {
	ifaces, err := net.Interfaces()
	if err != nil {
		return ""
	}
	for _, i := range ifaces {
		addrs, err := i.Addrs()
		if err != nil {
			continue
		}
		for _, a := range addrs {
			if ipn, ok := a.(*net.IPNet); ok && ipn.IP.String() == addr {
				return i.Name
			}
		}
	}
	return ""
}
