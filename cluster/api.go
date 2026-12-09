package cluster

import "time"

// Types of the /api/cluster endpoints, shared by the server and the
// `ollama cluster` commands.

// StatusResponse is returned by GET /api/cluster/status.
type StatusResponse struct {
	Version    string `json:"version"`
	LlamaCpp   string `json:"llama_cpp"`
	ConfigPath string `json:"config_path"`
	Config     Config `json:"config"`

	// Devices are all devices the scheduler sees, local and remote.
	Devices []DeviceStatus `json:"devices"`

	// Workers are the checks of the configured workers.
	Workers []WorkerCheck `json:"workers"`

	// Loaded are the models in memory and where they sit.
	Loaded []LoadedModel `json:"loaded"`

	// System is the memory of this machine.
	System *RAM `json:"system,omitempty"`

	// Warnings are problems the server can see on its own, a light
	// 'ollama cluster doctor' (no checks that need SSH to the workers).
	Warnings []Warning `json:"warnings"`
}

// Warning is one problem shown on the /cluster page.
type Warning struct {
	// Level is "warn" or "bad".
	Level string `json:"level"`
	Text  string `json:"text"`
	Fix   string `json:"fix,omitempty"`
}

// RAM is the system memory of this machine.
type RAM struct {
	Total uint64 `json:"total"`
	Free  uint64 `json:"free"`
}

// DeviceStatus is a device as the scheduler sees it.
type DeviceStatus struct {
	ID          string `json:"id"`
	Library     string `json:"library"`
	Name        string `json:"name"`
	Description string `json:"description"`
	TotalMemory uint64 `json:"total_memory"`
	FreeMemory  uint64 `json:"free_memory"`
	Integrated  bool   `json:"integrated,omitempty"`
	Remote      bool   `json:"remote,omitempty"`
}

// LoadedModel is a loaded model and its memory per device.
type LoadedModel struct {
	Model   string         `json:"model"`
	Context int            `json:"context"`
	Devices []DeviceMemory `json:"devices"`

	// TrainContext is the context the model was trained with.
	TrainContext int `json:"train_context,omitempty"`
	// Parallel is the number of requests the runner serves at once.
	Parallel int `json:"parallel,omitempty"`
	// Active is the number of requests using the model right now.
	Active int `json:"active"`
	// Loading is set while the model is still being loaded.
	Loading bool `json:"loading,omitempty"`
	// Tensor is set when the model runs with tensor parallelism across this
	// machine and the worker.
	Tensor bool `json:"tensor,omitempty"`
	// WorkerSlots are the RPC endpoints of the worker slots the model uses.
	WorkerSlots []string `json:"worker_slots,omitempty"`
	// FellBack is set when the model was placed on cluster workers but no
	// worker took it at the start, so it runs on this machine only.
	FellBack bool `json:"fell_back,omitempty"`
	// Size is the memory the model takes in total, VRAM the part on GPUs.
	Size uint64 `json:"size,omitempty"`
	VRAM uint64 `json:"vram,omitempty"`
	// Memory is the memory of the model by device and kind, from the
	// buffers llama-server logged at load.
	Memory []MemoryPart `json:"memory,omitempty"`

	// ExpiresAt is when an idle model is unloaded; KeepAlive below zero
	// means never.
	ExpiresAt time.Time     `json:"expires_at"`
	KeepAlive time.Duration `json:"keep_alive"`
	PID       int           `json:"pid,omitempty"`
}

// MemoryPart is the memory a model holds of one kind on one device.
type MemoryPart struct {
	// Device is the GPU, e.g. CUDA0 or RPC0[10.100.48.2:50052], or RAM.
	Device string `json:"device"`
	GPU    bool   `json:"gpu,omitempty"`
	// Kind: weights, MoE experts, MoE cache, draft weights, KV cache,
	// recurrent state or compute.
	Kind string `json:"kind"`
	// Pinned is system memory locked for the GPU (shown by Windows as
	// shared GPU memory).
	Pinned bool   `json:"pinned,omitempty"`
	Size   uint64 `json:"size"`
}

// DeviceMemory is the memory a model holds on one device.
type DeviceMemory struct {
	Name   string `json:"name"`
	Remote bool   `json:"remote,omitempty"`
	Size   uint64 `json:"size"`
}

// LinkRequest is the body of POST /api/cluster/link.
type LinkRequest struct {
	Digest string `json:"digest"`
	Path   string `json:"path"`
}

// LinkResponse is returned by POST /api/cluster/link.
type LinkResponse struct {
	Digest  string `json:"digest"`
	Path    string `json:"path"`
	Created bool   `json:"created"`
}

// LinksResponse is returned by GET /api/cluster/links.
type LinksResponse struct {
	Links []Link `json:"links"`
}

// RelinkResponse is returned by POST /api/cluster/relink.
type RelinkResponse struct {
	Changes []RelinkResult `json:"changes"`
}

// ModelsResponse is returned by GET /api/cluster/models.
type ModelsResponse struct {
	Models []ModelFiles `json:"models"`

	// Unused are the files in the Ollama blob store that no model references
	// (what a prune at the next start removes). Size is their size on disk.
	Unused []BlobFile `json:"unused,omitempty"`

	// Checked is set by servers that mark manifest blobs and list unused
	// files; an older server sends neither, so missing blobs cannot be told
	// apart.
	Checked bool `json:"checked,omitempty"`
}

// ModelFiles lists the blobs of one Ollama model and where their data is.
type ModelFiles struct {
	Model string     `json:"model"`
	Blobs []BlobFile `json:"blobs"`
}

// BlobFile is one blob of a model. Target is set when the blob is a link to
// a file in a repository copy; OK is false when that file is not reachable.
// Manifest marks the blob of a manifest (the model's own or a variant's of a
// manifest list), which may be missing without harm. Want is the size the
// manifest gives for a layer or config, 0 when it gives none.
type BlobFile struct {
	Digest   string `json:"digest"`
	Size     int64  `json:"size"`
	Want     int64  `json:"want,omitempty"`
	Target   string `json:"target,omitempty"`
	OK       bool   `json:"ok"`
	Manifest bool   `json:"manifest,omitempty"`
}

// WrongSize reports whether a blob is there but smaller than the manifest
// says: an interrupted download or a disk that ran full. A larger file is
// left alone: the registry serves some configs that differ from the size in
// their manifest, and Ollama loads them.
func WrongSize(b BlobFile) bool {
	return b.OK && b.Want > 0 && b.Size < b.Want
}

// NotStored reports whether a referenced blob has no file and no link in the
// store, so there is nothing to move. The references of a model include its
// own manifest digest, which has no blob when the manifest is kept in the
// older manifests/ tree, and the child manifests of every variant of a
// manifest list, of which only the pulled one is on disk.
func NotStored(b BlobFile) bool {
	return !b.OK && b.Target == ""
}
