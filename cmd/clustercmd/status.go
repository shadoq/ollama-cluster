package clustercmd

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"strconv"
	"strings"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/cluster"
)

// --- status -----------------------------------------------------------------

func statusCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "status",
		Short: "Show the machines, their memory and where loaded models sit",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			ctx := cmd.Context()
			m, err := detectMain(ctx, cmd)
			if err != nil {
				return err
			}
			if m.status == nil {
				return m.statusErr
			}
			printStatus(m)
			return nil
		},
	}
}

func printStatus(m *mainOllama) {
	st := m.status
	fmt.Printf("Ollama    %s (%s), llama.cpp %s\n", st.Version, m.where(), st.LlamaCpp)
	fmt.Printf("Policy    %s\n", policySummary(&st.Config))

	fmt.Println("\nMachines")
	for _, d := range st.Devices {
		where := "this machine"
		if d.Remote {
			where = d.Description
		} else if d.Description != "" {
			where = d.Description + ", this machine"
		}
		fmt.Printf("  %-26s %-40s %9s total %9s free\n", d.Name, where, humanBytes(d.TotalMemory), humanBytes(d.FreeMemory))
	}
	for _, c := range st.Workers {
		switch {
		case !c.Usable:
			fmt.Printf("  %-26s PROBLEM: %s\n  %-26s Fix: %s\n", c.Worker.Label(), c.Problem, "", c.Fix)
		default:
			fmt.Printf("  worker %-19s %s, %s, %s\n", c.Worker.Label(), c.Worker.Endpoint(), c.Status.TransportLabel(), busyState(c))
		}
	}
	if len(st.Config.Workers) == 0 {
		fmt.Println("  no second machine; add one with: ollama cluster add <user@host>")
	}

	fmt.Println("\nLoaded models")
	if len(st.Loaded) == 0 {
		fmt.Println("  none")
	}
	for _, l := range st.Loaded {
		var parts []string
		for _, d := range l.Devices {
			parts = append(parts, fmt.Sprintf("%s on %s", humanBytes(d.Size), d.Name))
		}
		note := ""
		if l.FellBack {
			note = "  (no worker took it at the start; it moves there on a request once the worker is back)"
		}
		fmt.Printf("  %-34s context %-7d %s%s\n", l.Model, l.Context, strings.Join(parts, " + "), note)
	}

	if len(st.Config.Locations) > 0 {
		fmt.Println("\nModel locations (in order)")
		for i, l := range st.Config.Locations {
			fmt.Printf("  %d. %s%s\n", i+1, l.Path, locationNote(l))
		}
	}
}

func locationNote(l cluster.Location) string {
	var notes []string
	if l.Archive {
		notes = append(notes, "archive, never loaded from")
	}
	if free, ok := diskFree(l.Path); ok {
		notes = append(notes, humanBytes(free)+" free")
	} else {
		notes = append(notes, "NOT AVAILABLE")
	}
	return " (" + strings.Join(notes, ", ") + ")"
}

// --- doctor -----------------------------------------------------------------

func doctorCmd() *cobra.Command {
	var fix, explain bool
	cmd := &cobra.Command{
		Use:   "doctor",
		Short: "Check everything the cluster depends on and explain each problem",
		Args:  cobra.NoArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			return runDoctor(cmd, fix, explain)
		},
	}
	cmd.Flags().BoolVar(&fix, "fix", false, "repair what is safe to repair (model links)")
	cmd.Flags().BoolVarP(&explain, "explain", "v", false, "also explain how each part works, measure disk speed and show where every model runs")
	return cmd
}

func runDoctor(cmd *cobra.Command, fix, explain bool) error {
	ctx := cmd.Context()
	r := &report{verbose: explain}

	m, err := detectMain(ctx, cmd)
	if err != nil {
		r.problem("Ollama", "does not answer", err.Error(), "start Ollama")
		return errors.New("1 problem")
	}
	r.ok("Ollama", fmt.Sprintf("%s (%s)", m.version, m.where()))
	r.how("The server that answers on " + m.api.base + ": it schedules models, runs llama.cpp for them and, with a worker, splits them over RPC.")

	if m.status == nil {
		if errors.Is(m.statusErr, errNoClusterAPI) {
			r.problem("Cluster build", "no", "The running Ollama is not an ollama-cluster build (an update may have replaced it).", "ollama cluster upgrade --image <cluster image>")
		} else {
			r.problem("Cluster", "status unavailable", m.statusErr.Error(), "check the Ollama log")
		}
		return fmt.Errorf("%d problem(s)", r.problems)
	}
	st := m.status
	r.ok("llama.cpp", st.LlamaCpp)
	r.how("The llama.cpp build inside Ollama; the worker must run the same one, since the RPC protocol changes between builds.")

	if c := m.container; c != nil {
		doctorContainer(ctx, r, m)
	}

	files, haveFiles := clusterFiles(ctx, m)
	store := storeDir(m)
	sd, haveStore := diskInfo{}, false
	if store != "" {
		sd, haveStore = diskOf(store)
	}
	if haveFiles {
		doctorStore(r, m, files, store, sd, haveStore)
	}
	doctorLocations(r, m, sd)
	root, _ := diskOf("/")
	doctorMounts(r, m, root)

	var links cluster.LinksResponse
	if err := m.api.do(ctx, http.MethodGet, "/api/cluster/links", nil, &links); err == nil {
		broken := 0
		for _, l := range links.Links {
			if !l.OK {
				broken++
			}
		}
		switch {
		case fix:
			var res cluster.RelinkResponse
			if err := m.api.do(ctx, http.MethodPost, "/api/cluster/relink", nil, &res); err != nil {
				r.problem("Model links", fmt.Sprintf("%d broken", broken), err.Error(), "")
			} else {
				missing := 0
				for _, c := range res.Changes {
					if c.Missing {
						missing++
						fmt.Printf("%14s missing everywhere: %s\n", "", c.From)
					}
				}
				if missing > 0 {
					r.problem("Model links", fmt.Sprintf("%d with no copy left", missing), "No location has these files anymore.", "ollama cluster pull <repo:tag> (downloads them again)")
				} else {
					r.ok("Model links", fmt.Sprintf("%d switched to the best copy, %d in total", len(res.Changes), len(links.Links)))
				}
			}
		case broken > 0:
			r.problem("Model links", fmt.Sprintf("%d of %d broken", broken, len(links.Links)), "Some model files point at a location that is not available.", "ollama cluster doctor --fix")
		case len(links.Links) > 0:
			r.ok("Model links", fmt.Sprintf("%d, all reachable", len(links.Links)))
		}
		r.how("A link is a blob in the store that points at a file in a location. When its disk is gone, --fix switches it to another location with the same file.")
		if unused, size := unusedMoved(&st.Config, links.Links); len(unused) > 0 {
			r.warn("Moved files", fmt.Sprintf("%d unused, %s", len(unused), humanBytes(uint64(size))), "No model uses these files moved by 'ollama cluster mv' anymore (the model was removed with 'ollama rm' or pulled again with new files).", removeCommand(unused))
		}
	}
	if haveFiles {
		doctorFiles(r, m, files, store)
	}

	if len(st.Config.Workers) == 0 {
		r.info("Worker", "none configured (ollama cluster add <user@host>)")
	}
	for _, c := range st.Workers {
		doctorWorker(ctx, r, m, c)
	}
	for _, w := range st.Config.Workers {
		if w.Disabled {
			r.info("Worker", w.Label()+" disabled in the configuration")
		}
	}

	doctorLocalGPU(ctx, r, m)

	if m.container != nil {
		logs := containerLogs(ctx, m.container.name(), "24h")
		// "skipped" is logged when the worker becomes unusable (also for a few
		// seconds during an upgrade, with no model loading); only "unavailable
		// at model start" means that a load really fell back to this machine.
		unusable := strings.Count(logs, "cluster worker skipped")
		fellBack := strings.Count(logs, "cluster worker unavailable at model start")
		fix := "docker logs " + m.container.name() + " 2>&1 | grep 'cluster worker'"
		switch {
		case fellBack > 0:
			r.warn("Fallbacks", fmt.Sprintf("%d in the last 24 h, worker unusable: %s", fellBack, times(unusable)), "Models loaded on this machine only because the worker failed when they started. Ollama kept working.", fix)
		case unusable > 0:
			r.info("Fallbacks", fmt.Sprintf("no failed start in the last 24 h; worker unusable %s (upgrades and restarts count too)", times(unusable)))
			r.explain("While the worker is unusable, models that need it load on this machine only. Details: "+fix, "")
		default:
			r.ok("Fallbacks", "none in the last 24 h")
			r.how("A fallback is a model that should have used the worker but loaded here only, because the worker was not usable at that moment.")
		}
	}

	if explain {
		explainSpeed(m, store, sd)
		explainModels(ctx, m, sd)
	}

	if r.problems > 0 {
		return fmt.Errorf("%d problem(s)", r.problems)
	}
	fmt.Println("Everything checked.")
	if !explain {
		fmt.Println("More on how it works, disk speeds and where every model runs: ollama cluster doctor --explain")
	}
	return nil
}

// containerLogs returns the log of a container; Ollama logs to stderr.
func containerLogs(ctx context.Context, name, since string) string {
	out, _ := exec.CommandContext(ctx, "docker", "logs", "--since", since, name).CombinedOutput()
	return string(out)
}

func doctorContainer(ctx context.Context, r *report, m *mainOllama) {
	c := m.container
	if imageHasCluster(ctx, c.Config.Image) {
		r.ok("Image", c.Config.Image)
		r.how("The Docker image Ollama runs from; 'ollama cluster upgrade --image' replaces it here and on the workers.")
	} else {
		r.problem("Image", c.Config.Image, "The image has no RPC module.", "ollama cluster upgrade --image <cluster image>")
	}
	if len(m.status.Config.Workers) == 0 {
		return
	}
	if c.HostConfig.NetworkMode == "host" {
		r.ok("Network", "host")
		r.how("Host networking lets Ollama reach the worker over the direct cable and use RDMA.")
	} else {
		r.warn("Network", c.HostConfig.NetworkMode, "RDMA needs host networking; the worker is reached over TCP, which is slower.", "ollama cluster add <worker> (recreates the container)")
	}
	if _, err := os.Stat("/dev/infiniband"); err == nil {
		if c.hasDevice("/dev/infiniband") {
			r.ok("RDMA device", "/dev/infiniband in the container")
			r.how("RDMA moves tensors between the machines without the CPU; without the device the link uses TCP.")
		} else {
			r.warn("RDMA device", "missing in the container", "Without it the link falls back to TCP.", "ollama cluster add <worker>")
		}
	}
	if c.memlockUnlimited() {
		r.ok("Locked memory", "unlimited")
	} else {
		r.warn("Locked memory", "limited", "RDMA needs unlimited locked memory (--ulimit memlock=-1).", "ollama cluster add <worker>")
	}
	if v, ok := c.env("OLLAMA_CONTEXT_LENGTH"); ok {
		r.ok("Context limit", v)
		r.how("OLLAMA_CONTEXT_LENGTH caps the context of every model, so large models do not reserve memory for their full trained context.")
	} else {
		r.warn("Context limit", "not set", "Large models take their full trained context and can fill both machines.", "ollama cluster add <worker> (sets OLLAMA_CONTEXT_LENGTH)")
	}
}

func doctorWorker(ctx context.Context, r *report, m *mainOllama, c cluster.WorkerCheck) {
	w := c.Worker
	name := "Worker"
	if !c.Usable {
		r.problem(name, w.Label(), c.Problem, c.Fix)
	} else {
		r.ok(name, fmt.Sprintf("%s %s, Ollama %s, %s", w.Label(), w.Endpoint(), c.Status.Version, busyState(c)))
		r.how("The worker runs llama.cpp RPC servers (one per slot) that hold the part of a split model that does not fit here; Ollama here sends it the work over the cable.")
	}
	if c.Status != nil {
		switch {
		case strings.HasPrefix(c.Status.Link, "RDMA"):
			r.ok("Transport", c.Status.Link+", last connection")
			r.how("RDMA is the fast path between the machines; it shows up after the first model has been split.")
		case c.Status.Link != "":
			r.warn("Transport", c.Status.Link+", last connection", "The worker offers RDMA, but the last connection stayed on TCP: model loading and generation are slower.", "check /dev/infiniband and memlock on both machines; docker logs of the worker show the RDMA lines")
		case strings.Contains(strings.ToUpper(c.Status.Transport), "RDMA"):
			r.ok("Transport", c.Status.TransportLabel())
		case c.Status.Transport != "":
			r.warn("Transport", c.Status.Transport, "The link runs without RDMA, model loading and generation are slower.", "check /dev/infiniband and memlock on the worker; ollama cluster upgrade")
		}
		if c.Status.Restarts > 0 {
			r.warn("RPC restarts", strconv.Itoa(c.Status.Restarts), "The RPC server on the worker exited and was started again. Last error: "+c.Status.LastError, "ollama cluster status")
		}
	}

	if w.SSH == "" {
		return
	}
	rm := remote{target: w.SSH}
	out, err := rm.run(ctx, fmt.Sprintf(`docker inspect %s --format 'container={{.State.Status}} restarts={{.RestartCount}}' 2>/dev/null
echo "gpu_apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v -e ggml-rpc -e rpc-server | tr '\n' ';')"
echo "containers=$(docker ps --format '{{.Names}} {{.Image}}' 2>/dev/null | grep -i -e llama -e vllm -e sglang -e ollama | grep -v %s | tr '\n' ';')"
`, workerContainer, workerContainer))
	if err != nil {
		r.problem("SSH", w.SSH, "Cannot reach the worker over SSH: "+err.Error(), "ssh "+w.SSH)
		return
	}
	for _, line := range strings.Split(out, "\n") {
		switch {
		case strings.HasPrefix(line, "container="):
			f := strings.Fields(line)
			if len(f) == 2 && !strings.HasSuffix(f[1], "=0") {
				r.warn("Worker restarts", strings.TrimPrefix(f[1], "restarts="), "Docker restarted the worker container.", "ssh "+w.SSH+" docker logs "+workerContainer)
			}
		case strings.HasPrefix(line, "gpu_apps="):
			if v := strings.Trim(strings.TrimPrefix(line, "gpu_apps="), ";"); v != "" {
				r.warn("Other GPU use", v, "Other processes use the GPU of the worker, it has less memory for Ollama.", "")
			}
		case strings.HasPrefix(line, "containers="):
			if v := strings.Trim(strings.TrimPrefix(line, "containers="), ";"); v != "" {
				r.warn("Other servers", v, "Other model servers run on the worker and compete for its memory.", "")
			}
		}
	}
	if w.LocalAddr != "" {
		switch firewallState(ctx, rm, w) {
		case "present":
			r.ok("Firewall", "worker ports only for "+w.LocalAddr)
		case "absent":
			if ruleState(ctx, rm, legacyFirewallRule(w)) == "present" {
				r.warn("Firewall", "outdated rule", "The firewall rule on the worker leaves the ports of the extra RPC servers and of tensor parallelism open.", "ssh -t "+w.SSH+" 'sudo iptables -I "+firewallRule(w)+" && sudo iptables -D "+legacyFirewallRule(w)+"'")
				break
			}
			r.warn("Firewall", "no rule", fmt.Sprintf("The worker listens only on the cable address %s, but any host on that link can use it (no authentication).", w.Addr), "ssh -t "+w.SSH+" sudo iptables -I "+firewallRule(w))
		default:
			r.info("Firewall", "not checked (sudo on the worker asks for a password)")
		}
	}
}

// times formats a count of occurrences: "1 time", "3 times".
func times(n int) string {
	if n == 1 {
		return "1 time"
	}
	return strconv.Itoa(n) + " times"
}
