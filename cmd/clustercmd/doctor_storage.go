package clustercmd

import (
	"context"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/envconfig"
)

// diskInfo describes the filesystem that holds a directory.
type diskInfo struct {
	Total, Free uint64
	Mount       string // mount point, "" when unknown
	FS          string // filesystem type (ext4, nfs4, cifs, ...)
	Source      string // device or remote share
	Options     string // options of the /etc/fstab entry
	Kind        string // NVMe, SSD, HDD, "USB 20 Gb/s <model>", NFS, SMB
	Network     bool
	Removable   bool
}

// label is a short description: "USB 20 Gb/s MZVL22T0, ext4".
func (d diskInfo) label() string {
	var parts []string
	if d.Kind != "" {
		parts = append(parts, d.Kind)
	}
	if d.FS != "" && !d.Network {
		parts = append(parts, d.FS)
	}
	if d.Network && d.Source != "" {
		parts = append(parts, d.Source)
	}
	return strings.Join(parts, ", ")
}

// usedPercent is how full the filesystem is, as df shows it.
func (d diskInfo) usedPercent() int {
	if d.Total == 0 {
		return 0
	}
	return int(100 * float64(d.Total-d.Free) / float64(d.Total))
}

// sameDiskAs reports whether two directories are on one filesystem.
func (d diskInfo) sameDiskAs(o diskInfo) bool {
	return d.Mount != "" && d.Mount == o.Mount && d.Source == o.Source
}

// Thresholds for the disk that holds the Ollama store: above storeFullPercent
// used or below storeMinFree free the doctor warns, and the models it
// suggests to move bring the disk down to storeTargetPercent.
const (
	storeFullPercent   = 90
	storeMinFree       = 50 << 30
	storeTargetPercent = 80
	storeMoveMin       = 10 << 30 // smaller models stay where they are
)

// storeDir returns the Ollama model directory as this machine sees it: for
// Ollama in Docker the host side of the bind mount.
func storeDir(m *mainOllama) string {
	if c := m.container; c != nil {
		dir, ok := c.env("OLLAMA_MODELS")
		if !ok {
			dir = "/root/.ollama/models"
		}
		if host, ok := c.hostPath(dir); ok {
			return host
		}
		return ""
	}
	return envconfig.Models()
}

// storeUsage returns the size of the regular files in the blob store; links
// to files elsewhere take no space there.
func storeUsage(dir string) (size int64, files int) {
	entries, err := os.ReadDir(filepath.Join(dir, "blobs"))
	if err != nil {
		return 0, 0
	}
	for _, e := range entries {
		if !e.Type().IsRegular() {
			continue
		}
		if fi, err := e.Info(); err == nil {
			size += fi.Size()
			files++
		}
	}
	return size, files
}

// storeModel is a model with data in the Ollama store and how much.
type storeModel struct {
	name string
	size int64
}

// modelsInStore returns the models by the size of their data in the store,
// largest first; a blob shared by several models counts for the first.
func modelsInStore(files cluster.ModelsResponse) []storeModel {
	seen := map[string]bool{}
	var out []storeModel
	for _, mf := range files.Models {
		var size int64
		for _, b := range mf.Blobs {
			if b.Target != "" || !b.OK || b.Size < cluster.MinMoveSize || seen[b.Digest] {
				continue
			}
			seen[b.Digest] = true
			size += b.Size
		}
		if size > 0 {
			out = append(out, storeModel{mf.Model, size})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].size > out[j].size })
	return out
}

// doctorStore checks the disk that holds the Ollama store and, when it is
// nearly full, suggests which models to move to which location.
func doctorStore(r *report, m *mainOllama, files cluster.ModelsResponse, store string, sd diskInfo, haveStore bool) {
	if store == "" {
		r.info("Store", "not found on this machine (the models directory of the container is not a bind mount)")
		return
	}
	if !haveStore {
		r.problem("Store", store, "The models directory is not readable from here.", "")
		return
	}
	size, n := storeUsage(store)
	r.ok("Store", fmt.Sprintf("%s, %s in %d files", store, humanBytes(uint64(size)), n))
	r.how("Ollama keeps every model here (blobs/ and manifests/) unless its files were moved to a location " +
		"with 'ollama cluster mv' or come from a repository copy; then the blob is a link and takes no space here. " +
		"New pulls always land here.")

	value := fmt.Sprintf("%s, %d%% full, %s free", dash(sd.label()), sd.usedPercent(), humanBytes(sd.Free))
	if sd.Total == 0 || (sd.usedPercent() < storeFullPercent && sd.Free >= storeMinFree) {
		r.ok("Store disk", value)
		return
	}

	// largest models first until the disk would be below the target
	cfg := m.config()
	excess := int64(sd.Total-sd.Free) - int64(float64(sd.Total)*storeTargetPercent/100)
	var pick []string
	var freed int64
	for _, sm := range modelsInStore(files) {
		if freed >= excess || sm.size < storeMoveMin {
			break
		}
		pick = append(pick, sm.name)
		freed += sm.size
	}

	why := "New models are pulled to this disk; when it fills up, pulls fail and the system may stop working."
	fix := ""
	if len(pick) > 0 {
		dst := ""
		for _, l := range cfg.Locations {
			ld, ok := diskOf(l.Path)
			if l.Archive || !ok || ld.sameDiskAs(sd) || ld.Free < uint64(freed) {
				continue
			}
			dst = l.Path
			break
		}
		why += fmt.Sprintf(" Moving the %d largest models frees %s.", len(pick), humanBytes(uint64(freed)))
		if dst != "" {
			fix = "ollama cluster mv " + strings.Join(pick, " ") + " " + dst
		} else {
			fix = "add a location on another disk (ollama cluster locations add <dir>), then: ollama cluster mv " + strings.Join(pick, " ") + " <dir>"
		}
	}
	r.warn("Store disk", value, why, fix)
}

// doctorLocations checks each location: available, visible to Docker, and
// sensible for loading models (a slow network share should be an archive).
func doctorLocations(r *report, m *mainOllama, sd diskInfo) {
	cfg := m.config()
	sawLocal := false
	for i, loc := range cfg.Locations {
		d, ok := diskOf(loc.Path)
		switch {
		case !ok:
			r.problem("Location", loc.Path, "The directory is not available (disk not mounted or node powered off). Models linked there load from the next location that has a copy.", "mount it, or: ollama cluster locations remove "+loc.Path)
			continue
		case m.container != nil && !m.container.mounted(loc.Path):
			r.problem("Location", loc.Path, "Ollama in Docker does not see this directory at the same path.", "ollama cluster locations add "+loc.Path+" (it recreates the container with the location mounted)")
			continue
		}

		var notes []string
		if l := d.label(); l != "" {
			notes = append(notes, l)
		}
		if loc.Archive {
			notes = append(notes, "archive")
		}
		if d.sameDiskAs(sd) {
			notes = append(notes, "same disk as the store")
		}
		notes = append(notes, humanBytes(d.Free)+" free")
		value := fmt.Sprintf("%d. %s (%s)", i+1, loc.Path, strings.Join(notes, ", "))

		switch {
		case !loc.Archive && d.Kind == "SMB":
			r.warn("Location", value, "Models load from this SMB share, which is usually much slower than a local disk and stops working when the NAS is away.", "ollama cluster locations add "+loc.Path+" --archive")
		case !loc.Archive && d.Network && !sawLocal && hasLocalAfter(cfg.Locations[i+1:]):
			r.ok("Location", value)
			r.how("A network disk comes before a local one: Ollama links repository copies to the first location that has them. Fine when the network is fast (NFS over the direct cable); otherwise move it down with --position.")
		default:
			r.ok("Location", value)
		}
		if !loc.Archive && !d.Network {
			sawLocal = true
		}
	}
	if len(cfg.Locations) > 0 {
		r.how("Locations hold repository copies (hf/<owner>/<repo>) and files moved with 'ollama cluster mv' (ollama/blobs). " +
			"The order matters for copies: a blob links to the copy in the first location that has it and switches to the next one when that disk is gone. " +
			"An archive keeps copies but is never loaded from.")
	}
}

func hasLocalAfter(locs []cluster.Location) bool {
	for _, l := range locs {
		if d, ok := diskOf(l.Path); ok && !l.Archive && !d.Network {
			return true
		}
	}
	return false
}

// doctorMounts lists the directories mounted into the container that sit on
// a removable or network disk: when such a disk is missing as the container
// starts, the container does not start or sees an empty directory.
func doctorMounts(r *report, m *mainOllama, root diskInfo) {
	c := m.container
	if c == nil {
		return
	}
	var risky []string
	for _, mt := range c.Mounts {
		if mt.Type != "bind" {
			continue
		}
		d, ok := diskOf(mt.Source)
		if !ok || d.Mount == "" || d.Mount == "/" || d.sameDiskAs(root) {
			continue
		}
		var why []string
		if d.Network {
			why = append(why, d.Kind)
		} else if d.Removable {
			why = append(why, strings.Fields(d.Kind)[0])
		}
		for _, o := range []string{"nofail", "x-systemd.automount"} {
			if hasOption(d.Options, o) {
				why = append(why, o)
			}
		}
		if len(why) > 0 {
			risky = append(risky, fmt.Sprintf("%s (%s)", mt.Source, strings.Join(why, ", ")))
		}
	}
	if len(risky) == 0 {
		return
	}
	r.info("Mounts", fmt.Sprintf("%d on removable or network disks", len(risky)))
	for _, s := range risky {
		fmt.Printf("%14s %s\n", "", s)
	}
	r.explain("If one of these disks is missing when the container starts, Docker fails to start it (automount) or mounts an empty directory; models with files there do not load until the disk is back.",
		"after the disk is back: docker restart "+c.name())
}

func hasOption(opts, o string) bool {
	for _, x := range strings.Split(opts, ",") {
		if x == o {
			return true
		}
	}
	return false
}

// doctorFiles checks that every file a model references is there and finds
// files in the store that no model uses.
func doctorFiles(r *report, m *mainOllama, files cluster.ModelsResponse, store string) {
	if !files.Checked {
		r.info("Model files", "not checked (the running Ollama is older than this client: ollama cluster upgrade)")
		return
	}
	var damaged, names, bad []string
	benign := 0
	for _, mf := range files.Models {
		var missing []string
		for _, b := range mf.Blobs {
			if cluster.WrongSize(b) {
				missing = append(missing, fmt.Sprintf("%s has %s of %s", shortDigest(b.Digest), humanBytes(uint64(b.Size)), humanBytes(uint64(b.Want))))
				if p := filepath.Join(store, "blobs", strings.Replace(b.Digest, ":", "-", 1)); store != "" && !slices.Contains(bad, p) {
					bad = append(bad, p)
				}
				continue
			}
			if !cluster.NotStored(b) {
				continue
			}
			if b.Manifest {
				benign++
				continue
			}
			missing = append(missing, shortDigest(b.Digest)+" missing")
		}
		if len(missing) > 0 {
			damaged = append(damaged, fmt.Sprintf("%s (%s)", mf.Model, strings.Join(missing, ", ")))
			names = append(names, mf.Model)
		}
	}
	switch {
	case len(damaged) > 0:
		// a pull keeps a blob that exists whatever its size, so the bad
		// files go first
		fix := "ollama pull " + strings.Join(names, " ")
		if len(bad) > 0 {
			fix = removeCommand(bad) + " && " + fix
		}
		r.problem("Model files", fmt.Sprintf("%d model(s) damaged", len(damaged)),
			"Files of these models are missing or smaller than the manifest says (an interrupted download or a full disk); they do not load and 'ollama ls' does not show them: "+strings.Join(damaged, "; "),
			fix+"  (or remove them: ollama rm "+strings.Join(names, " ")+")")
	case len(files.Models) > 0:
		r.ok("Model files", fmt.Sprintf("%d models, all files present", len(files.Models)))
	}
	if benign > 0 {
		r.how(fmt.Sprintf("%d referenced manifests have no blob: models kept in the older manifests/ tree and variants of a manifest list that were not pulled (e.g. the MLX build of a model pulled as GGUF). That is normal.", benign))
	}

	var size int64
	n := 0
	for _, b := range files.Unused {
		if b.Target == "" {
			size += b.Size
			n++
		}
	}
	if n == 0 {
		return
	}
	value := fmt.Sprintf("%d, %s", n, humanBytes(uint64(size)))
	why := "No model references these files in the store."
	fix := "restart Ollama (it removes unused files when it starts)"
	if m.container != nil {
		fix = "docker restart " + m.container.name() + " (Ollama removes unused files when it starts)"
		if v, ok := m.container.env("OLLAMA_NOPRUNE"); ok && v != "" && v != "0" && v != "false" {
			why += " OLLAMA_NOPRUNE is set, so Ollama keeps them."
			fix = "remove OLLAMA_NOPRUNE from the container, or delete the files"
		}
	}
	if size < 1<<30 {
		r.info("Unused files", value)
		return
	}
	r.warn("Unused files", value, why, fix)
}

// doctorLocalGPU reports other processes on the GPU of this machine, which
// leave less memory for Ollama.
func doctorLocalGPU(ctx context.Context, r *report, m *mainOllama) {
	out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader").Output()
	if err != nil {
		return
	}
	var others []string
	for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		f := strings.Split(line, ",")
		if len(f) < 3 {
			continue
		}
		pid, name := strings.TrimSpace(f[0]), strings.TrimSpace(f[1])
		// a process that is starting or exiting, or one in another PID
		// namespace, shows as "[No data]" or "[Not Found]"
		if strings.HasPrefix(name, "[") {
			cmd := procName(pid)
			if cmd == "" {
				continue // exited since nvidia-smi listed it
			}
			name = cmd
		}
		if ollamaProcess(name) || (m.container != nil && inContainer(pid, m.container.ID)) {
			continue
		}
		mem := strings.TrimSpace(f[2])
		if strings.Contains(mem, "N/A") {
			mem = ""
		} else {
			mem = " " + mem
		}
		others = append(others, filepath.Base(name)+mem)
	}
	if len(others) == 0 {
		r.ok("GPU here", "used by Ollama only")
		return
	}
	r.warn("GPU here", strings.Join(others, "; "), "Other processes use the GPU of this machine: Ollama has less memory, models are split or loaded on the worker sooner, and benchmarks are slower.", "")
}

// procName returns the program of a process from /proc, "" when unknown.
func procName(pid string) string {
	b, err := os.ReadFile(filepath.Join("/proc", pid, "cmdline"))
	if err != nil {
		return ""
	}
	name, _, _ := strings.Cut(string(b), "\x00")
	return name
}

// inContainer reports whether a process runs in the Docker container with
// the given ID (its cgroup names the container).
func inContainer(pid, id string) bool {
	if id == "" {
		return false
	}
	b, err := os.ReadFile(filepath.Join("/proc", pid, "cgroup"))
	return err == nil && strings.Contains(string(b), id)
}

func ollamaProcess(name string) bool {
	base := filepath.Base(name)
	for _, s := range []string{"ollama", "llama-server", "rpc-server", "ggml-rpc"} {
		if strings.Contains(base, s) {
			return true
		}
	}
	return false
}

// --- --explain ---------------------------------------------------------------

// largestFile returns the largest regular file under dir, looking at no more
// than limit entries so a large share does not hold the doctor up.
func largestFile(dir string, limit int) string {
	best, bestSize, seen := "", int64(0), 0
	_ = filepath.WalkDir(dir, func(p string, e fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if seen++; seen > limit {
			return filepath.SkipAll
		}
		if !e.Type().IsRegular() {
			return nil
		}
		if fi, err := e.Info(); err == nil && fi.Size() > bestSize {
			best, bestSize = p, fi.Size()
		}
		return nil
	})
	return best
}

// explainSpeed measures the read speed of the store and every location, one
// per disk.
func explainSpeed(m *mainOllama, store string, sd diskInfo) {
	type target struct {
		label, dir string
		d          diskInfo
	}
	var ts []target
	if store != "" {
		ts = append(ts, target{"store", filepath.Join(store, "blobs"), sd})
	}
	for _, l := range m.config().Locations {
		if d, ok := diskOf(l.Path); ok {
			ts = append(ts, target{l.Path, l.Path, d})
		}
	}

	fmt.Println("\nRead speed (one large model file per disk, past the page cache, up to 1 GB or 2 s)")
	var done []diskInfo
	for _, t := range ts {
		dup := false
		for _, d := range done {
			if d.sameDiskAs(t.d) {
				dup = true
			}
		}
		if dup {
			continue
		}
		done = append(done, t.d)
		f := largestFile(t.dir, 5000)
		if f == "" {
			fmt.Printf("  %-28s no model file to read\n", t.label)
			continue
		}
		bps, err := readSpeed(f, 1<<30)
		if err != nil {
			fmt.Printf("  %-28s %v\n", t.label, err)
			continue
		}
		fmt.Printf("  %-28s %s/s  %s\n", t.label, humanBytes(uint64(bps)), dash(t.d.label()))
	}
	fmt.Println("  A cold load reads the whole model file at this speed; a model loaded before is often still in the page cache.")
}

// explainModels prints where each model runs and where its files are.
func explainModels(ctx context.Context, m *mainOllama, sd diskInfo) {
	rows, err := listRows(ctx, m, "")
	if err != nil {
		fmt.Printf("\nModels: %v\n", err)
		return
	}
	cfg := m.config()
	st := m.status

	fmt.Println("\nModels: where they run and where their files are")
	fmt.Printf("  Policy: %s\n", policySummary(cfg))
	fmt.Println("  RUNS: a rule (ollama cluster policy model) wins, then tensor parallelism when it is on, then the policy;")
	fmt.Println("        auto means this machine when the model fits (file size + 10%), else split with the worker.")

	disks := map[string]string{}
	kindOf := func(place string) string {
		if place == "store" {
			return "store (" + dash(firstWord(sd.Kind)) + ")"
		}
		if k, ok := disks[place]; ok {
			return k
		}
		k := place
		if d, ok := diskOf(place); ok && d.Kind != "" {
			k += " (" + firstWord(d.Kind) + ")"
		}
		disks[place] = k
		return k
	}

	w := 4
	for _, r := range rows {
		w = max(w, len(r.Name))
	}
	fmt.Printf("\n  %-*s  %9s  %-22s  %-34s  %s\n", w, "NAME", "SIZE", "RUNS", "FILES", "NOW")
	for _, r := range rows {
		runs := cfg.Placement(r.Name, uint64(r.Size))
		if runs == cluster.PlaceAuto {
			runs = r.Fits
		}
		if _, ok := cfg.Rule(r.Name); ok {
			runs = "rule: " + runs
		} else if cfg.Tensor && runs == cluster.PlaceTensor {
			runs = "tensor (default)"
		}

		files := r.Files
		switch files {
		case "unknown", "mixed":
		default:
			files = kindOf(files)
		}
		if r.Broken > 0 {
			files += fmt.Sprintf(", %d broken", r.Broken)
		}

		now := "-"
		for _, l := range st.Loaded {
			if sameModel(l.Model, r.Name) {
				now = placement(st, l)
			}
		}
		fmt.Printf("  %-*s  %9s  %-22s  %-34s  %s\n", w, r.Name, humanBytes(uint64(r.Size)), runs, files, now)
	}
}

func firstWord(s string) string {
	if f := strings.Fields(s); len(f) > 0 {
		return f[0]
	}
	return ""
}

// clusterFiles fetches the blobs of every model; an older server has no such
// endpoint and the checks that need it are skipped.
func clusterFiles(ctx context.Context, m *mainOllama) (cluster.ModelsResponse, bool) {
	var files cluster.ModelsResponse
	if err := m.api.do(ctx, http.MethodGet, "/api/cluster/models", nil, &files); err != nil {
		return files, false
	}
	return files, true
}
