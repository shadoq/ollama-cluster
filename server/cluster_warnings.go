package server

import (
	"context"
	"fmt"
	"os"
	"sync"
	"time"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
)

// diskFullPercent is the filled share of a disk with models from which the
// page warns.
const diskFullPercent = 95

// hotGPU is the GPU temperature in °C from which the page warns.
const hotGPU = 85

// storageWarnings are the checks of the model disks and links. Network disks
// can hang a stat for a long time, so they run in the background at most
// once a minute and the status shows the last result.
var storageWarnings struct {
	sync.Mutex
	at       time.Time
	running  bool
	warnings []cluster.Warning
}

func cachedStorageWarnings(cfg *cluster.Config) []cluster.Warning {
	storageWarnings.Lock()
	defer storageWarnings.Unlock()
	if !storageWarnings.running && time.Since(storageWarnings.at) > time.Minute {
		storageWarnings.running = true
		go func() {
			w := checkStorage(cfg)
			storageWarnings.Lock()
			storageWarnings.warnings, storageWarnings.at, storageWarnings.running = w, time.Now(), false
			storageWarnings.Unlock()
		}()
	}
	return storageWarnings.warnings
}

// checkStorage checks the model store, the locations of model copies and the
// links of blobs to them.
func checkStorage(cfg *cluster.Config) []cluster.Warning {
	var out []cluster.Warning
	full := func(name, path string) {
		free, total, ok := cluster.DiskUsage(path)
		if !ok || total == 0 {
			return
		}
		if used := 100 * (total - free) / total; used >= diskFullPercent {
			out = append(out, cluster.Warning{Level: "warn",
				Text: fmt.Sprintf("%s %s is %d%% full, %s free", name, path, used, format.HumanBytes2(free)),
				Fix:  "ollama cluster mv <model> <location> moves models to another disk"})
		}
	}
	full("Model store", envconfig.Models())
	for _, l := range cfg.Locations {
		if _, err := os.Stat(l.Path); err != nil {
			out = append(out, cluster.Warning{Level: "bad",
				Text: fmt.Sprintf("Location %s cannot be read: %v", l.Path, err),
				Fix:  "mount the disk, then docker restart ollama"})
			continue
		}
		if !l.Archive {
			full("Location", l.Path)
		}
	}
	if links, err := cluster.Links(); err == nil {
		broken := 0
		for _, l := range links {
			if !l.OK {
				broken++
			}
		}
		if broken > 0 {
			out = append(out, cluster.Warning{Level: "bad",
				Text: fmt.Sprintf("%d model file(s) link to a file that cannot be read; these models do not load", broken),
				Fix:  "check the disks, then ollama cluster relink"})
		}
	}
	return out
}

// clusterWarnings collects what the /cluster page warns about: workers that
// are not used or restart, hot GPUs, failed model loads and storage.
func clusterWarnings(cfg *cluster.Config, workers []cluster.WorkerCheck, act cluster.ActivityResponse) []cluster.Warning {
	out := []cluster.Warning{}
	for _, w := range workers {
		if !w.Usable {
			out = append(out, cluster.Warning{Level: "bad", Text: w.Problem, Fix: w.Fix})
			continue
		}
		st := w.Status
		if st == nil {
			continue
		}
		if st.Restarts > 0 {
			text := fmt.Sprintf("RPC server on worker %s restarted %d time(s)", w.Worker.Label(), st.Restarts)
			if st.LastError != "" {
				text += ", last error: " + st.LastError
			}
			out = append(out, cluster.Warning{Level: "warn", Text: text, Fix: "docker logs ollama-cluster-worker (on the worker)"})
		}
		if g := st.GPU; g != nil && g.Temperature >= hotGPU {
			out = append(out, cluster.Warning{Level: "warn", Text: fmt.Sprintf("GPU of worker %s is at %.0f °C", w.Worker.Label(), g.Temperature)})
		}
	}
	if g := cluster.ReadGPU(context.Background()); g != nil && g.Temperature >= hotGPU {
		out = append(out, cluster.Warning{Level: "warn", Text: fmt.Sprintf("GPU of this machine is at %.0f °C", g.Temperature)})
	}
	hour := act.Now.Add(-time.Hour)
	// newest first: a model that loaded after it failed is fine
	seen := map[string]bool{}
	for _, l := range act.Loads {
		if l.Running || seen[l.Model] {
			continue
		}
		seen[l.Model] = true
		if l.Error != "" && l.Start.After(hour) {
			out = append(out, cluster.Warning{Level: "warn", Text: fmt.Sprintf("%s failed to load at %s: %s", l.Model, l.Start.Local().Format("15:04"), l.Error)})
		}
	}
	return append(out, cachedStorageWarnings(cfg)...)
}
