package cluster

import (
	"context"
	"fmt"
	"log/slog"
	"sort"
	"strings"
	"sync"
	"time"
)

// Activity keeps what the server did recently in memory: requests in flight,
// the last finished requests and the last log entries. The /cluster page and
// GET /api/cluster/activity show it. Nothing is written to disk.
type Activity struct {
	mu       sync.Mutex
	started  time.Time
	nextID   uint64
	inFlight map[uint64]*Request
	done     []Request // finished requests of the last day, oldest first
	samples  []Sample  // load every few seconds, oldest first
	log      []LogEntry
	loads    []LoadEvent // model loads, oldest first
	nextLoad uint64
	total    int
	errors   int
	byModel  map[string]int
}

// Request is one HTTP request to the API.
type Request struct {
	ID       uint64        `json:"id"`
	Start    time.Time     `json:"start"`
	Method   string        `json:"method"`
	Path     string        `json:"path"`
	Model    string        `json:"model,omitempty"`
	Client   string        `json:"client,omitempty"`
	Status   int           `json:"status,omitempty"`
	Duration time.Duration `json:"duration"`
	Bytes    int           `json:"bytes,omitempty"`
	Tokens

	// Waiting is set while the request waits for its model: in the queue of
	// the scheduler or for the model to load. Queued is how long it waited.
	Waiting bool          `json:"waiting,omitempty"`
	Queued  time.Duration `json:"queued,omitempty"`
	waitAt  time.Time
	// Loading is the part of Queued in which the model was loading.
	Loading time.Duration `json:"loading,omitempty"`

	// FirstToken is the time from the start of the request to its first
	// token, Reason why the generation ended (stop, length, tool_calls,
	// canceled), Place where the model ran (here, worker, split, tensor,
	// cpu) and Context the context one request may use there.
	FirstToken time.Duration `json:"first_token,omitempty"`
	Reason     string        `json:"reason,omitempty"`
	Place      string        `json:"place,omitempty"`
	Context    int           `json:"context,omitempty"`

	// Details is kept for the requests the page lists only.
	Details *RequestDetails `json:"details,omitempty"`

	// measured sums up what the runner reported for the request, see AddRun
	measured Run
	runs     int
}

// RequestDetails is what a client asked for, without any content: the page
// has no authentication.
type RequestDetails struct {
	UserAgent string `json:"user_agent,omitempty"`
	BodyBytes int64  `json:"body_bytes,omitempty"`

	// The rest is known for chat and generate requests of all APIs.
	Known    bool   `json:"known,omitempty"`
	Stream   bool   `json:"stream,omitempty"`
	Think    string `json:"think,omitempty"` // on, off or a level; empty when not set
	Messages int    `json:"messages,omitempty"`
	Tools    int    `json:"tools,omitempty"`
	Images   int    `json:"images,omitempty"`
	Format   string `json:"format,omitempty"`  // json or schema
	Options  string `json:"options,omitempty"` // the numeric options the request sets
}

// Tokens are the token counts a generation response reports. GenDuration is
// the generation time without the prompt; it is zero when the response does
// not report it (OpenAI-compatible endpoints).
type Tokens struct {
	PromptTokens int           `json:"prompt_tokens,omitempty"`
	GenTokens    int           `json:"gen_tokens,omitempty"`
	GenDuration  time.Duration `json:"gen_duration,omitempty"`

	// PromptTokens counts the whole prompt. CachedTokens of them were still
	// in the cache of the model; PrefillTokens were computed, which took
	// PromptDuration. Zero when the response does not report the time.
	CachedTokens   int           `json:"cached_tokens,omitempty"`
	PrefillTokens  int           `json:"prefill_tokens,omitempty"`
	PromptDuration time.Duration `json:"prompt_duration,omitempty"`

	// DraftTokens were proposed by the draft model or MTP head,
	// DraftAccepted of them were right.
	DraftTokens   int `json:"draft_tokens,omitempty"`
	DraftAccepted int `json:"draft_accepted,omitempty"`
}

// LogEntry is one server log record at level INFO or above.
type LogEntry struct {
	Time    time.Time `json:"time"`
	Level   string    `json:"level"`
	Message string    `json:"message"`
	Attrs   string    `json:"attrs,omitempty"`
}

// ActivityResponse is returned by GET /api/cluster/activity.
type ActivityResponse struct {
	StartedAt time.Time      `json:"started_at"`
	Now       time.Time      `json:"now"`
	Total     int            `json:"total"`
	Errors    int            `json:"errors"`
	ByModel   map[string]int `json:"by_model"`
	InFlight  []Request      `json:"in_flight"`
	Recent    []Request      `json:"recent"`
	Log       []LogEntry     `json:"log"`
	Loads     []LoadEvent    `json:"loads"`
}

const (
	keepRequests = 200 // shown as the last requests
	keepLog      = 300
	keepLoads    = 200
	keepDone     = 50000
	keepHistory  = 48 * time.Hour

	// Request fields come from clients; long values are cut and the count
	// per model keeps at most maxModels names, the rest go to otherModels.
	maxField    = 256
	maxModels   = 500
	otherModels = "(other)"
)

func clip(s string) string {
	if len(s) <= maxField {
		return s
	}
	return strings.ToValidUTF8(s[:maxField], "") + "..."
}

// End is when the request finished.
func (r Request) End() time.Time {
	return r.Start.Add(r.Duration)
}

// Recorder is the activity of this server process.
var Recorder = NewActivity()

func NewActivity() *Activity {
	return &Activity{
		started:  time.Now(),
		inFlight: map[uint64]*Request{},
		byModel:  map[string]int{},
	}
}

// Begin records a request that has started and returns its id.
func (a *Activity) Begin(r Request) uint64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.nextID++
	r.ID = a.nextID
	r.Path, r.Client, r.Model = clip(r.Path), clip(r.Client), clip(r.Model)
	if r.Start.IsZero() {
		r.Start = time.Now()
	}
	if r.Details != nil {
		r.Details.UserAgent = clip(r.Details.UserAgent)
	}
	a.inFlight[r.ID] = &r
	return r.ID
}

// SetModel adds the model name to a request in flight.
func (a *Activity) SetModel(id uint64, model string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if r, ok := a.inFlight[id]; ok {
		r.Model = clip(model)
	}
}

// End records the result of a request.
func (a *Activity) End(id uint64, status, bytes int, t Tokens) {
	a.mu.Lock()
	defer a.mu.Unlock()
	r, ok := a.inFlight[id]
	if !ok {
		return
	}
	delete(a.inFlight, id)
	r.Status = status
	r.Bytes = max(bytes, 0)
	r.Duration = time.Since(r.Start)
	r.Tokens = t
	if r.runs > 0 {
		r.Tokens = r.measured.Tokens
		// the runner does not know that its text was parsed as a tool call
		if r.Reason != ReasonToolCalls && r.measured.Reason != "" {
			r.Reason = r.measured.Reason
		}
	}
	if r.Waiting {
		r.Waiting = false
		r.Queued += time.Since(r.waitAt)
		r.Loading += a.loadingLocked(r.Model, r.waitAt)
	}
	a.total++
	if status >= 500 {
		a.errors++
	}
	if r.Model != "" {
		if _, ok := a.byModel[r.Model]; ok || len(a.byModel) < maxModels {
			a.byModel[r.Model]++
		} else {
			a.byModel[otherModels]++
		}
	}
	// appended when finished, so the list is ordered by end time
	a.done = append(a.done, *r)
	if i := len(a.done) - keepRequests - 1; i >= 0 {
		a.done[i].Details = nil
	}
	a.done = trimOld(a.done, keepDone, Request.End)
}

// trimOld drops entries beyond limitN and older than keepHistory. Entries are
// oldest first. Trimming copies the slice, so it waits until there is a
// batch to drop; readers filter by time anyway.
func trimOld[T any](s []T, limitN int, at func(T) time.Time) []T {
	cut := len(s) - limitN
	if cut < 0 {
		cut = 0
	}
	limit := time.Now().Add(-keepHistory)
	for cut < len(s) && at(s[cut]).Before(limit) {
		cut++
	}
	if cut < 1024 && len(s) <= limitN+limitN/10 {
		return s
	}
	return append(s[:0:0], s[cut:]...)
}

// Log records a log entry.
func (a *Activity) Log(e LogEntry) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.log = append(a.log, e)
	if len(a.log) > keepLog {
		a.log = append([]LogEntry(nil), a.log[len(a.log)-keepLog:]...)
	}
}

// Snapshot returns the activity, newest first.
func (a *Activity) Snapshot() ActivityResponse {
	a.mu.Lock()
	defer a.mu.Unlock()
	now := time.Now()
	resp := ActivityResponse{
		StartedAt: a.started,
		Now:       now,
		Total:     a.total,
		Errors:    a.errors,
		ByModel:   map[string]int{},
		InFlight:  []Request{},
		Recent:    make([]Request, 0, keepRequests),
		Log:       make([]LogEntry, 0, len(a.log)),
	}
	for k, v := range a.byModel {
		resp.ByModel[k] = v
	}
	for _, r := range a.inFlight {
		c := *r
		c.Duration = now.Sub(c.Start)
		if c.Waiting {
			c.Queued += now.Sub(c.waitAt)
		}
		resp.InFlight = append(resp.InFlight, c)
	}
	sort.Slice(resp.InFlight, func(i, j int) bool { return resp.InFlight[i].Start.Before(resp.InFlight[j].Start) })
	for i := len(a.done) - 1; i >= 0 && len(resp.Recent) < keepRequests; i-- {
		resp.Recent = append(resp.Recent, a.done[i])
	}
	for i := len(a.log) - 1; i >= 0; i-- {
		resp.Log = append(resp.Log, a.log[i])
	}
	resp.Loads = make([]LoadEvent, 0, len(a.loads))
	for i := len(a.loads) - 1; i >= 0; i-- {
		l := a.loads[i]
		if l.Running {
			l.Duration = now.Sub(l.Start)
		}
		resp.Loads = append(resp.Loads, l)
	}
	return resp
}

// --- log capture ------------------------------------------------------------

var teeOnce sync.Once

// CaptureLog makes the default logger also record INFO and above in
// Recorder. It is safe to call more than once.
func CaptureLog() {
	teeOnce.Do(func() {
		slog.SetDefault(slog.New(&teeHandler{inner: slog.Default().Handler(), rec: Recorder}))
	})
}

type teeHandler struct {
	inner slog.Handler
	rec   *Activity
	attrs []slog.Attr
	group string
}

func (h *teeHandler) Enabled(ctx context.Context, l slog.Level) bool {
	return l >= slog.LevelInfo || h.inner.Enabled(ctx, l)
}

func (h *teeHandler) Handle(ctx context.Context, r slog.Record) error {
	if r.Level >= slog.LevelInfo {
		var b strings.Builder
		write := func(a slog.Attr) {
			if b.Len() > 0 {
				b.WriteByte(' ')
			}
			fmt.Fprintf(&b, "%s=%v", a.Key, a.Value.Resolve())
		}
		for _, a := range h.attrs {
			write(a)
		}
		r.Attrs(func(a slog.Attr) bool {
			write(h.qualify(a))
			return true
		})
		h.rec.Log(LogEntry{Time: r.Time, Level: r.Level.String(), Message: r.Message, Attrs: b.String()})
	}
	if h.inner.Enabled(ctx, r.Level) {
		return h.inner.Handle(ctx, r)
	}
	return nil
}

// qualify prefixes the key with the current group, as text handlers do.
func (h *teeHandler) qualify(a slog.Attr) slog.Attr {
	if h.group != "" {
		a.Key = h.group + "." + a.Key
	}
	return a
}

func (h *teeHandler) WithAttrs(as []slog.Attr) slog.Handler {
	attrs := append([]slog.Attr(nil), h.attrs...)
	for _, a := range as {
		attrs = append(attrs, h.qualify(a))
	}
	return &teeHandler{inner: h.inner.WithAttrs(as), rec: h.rec, attrs: attrs, group: h.group}
}

func (h *teeHandler) WithGroup(name string) slog.Handler {
	g := name
	if h.group != "" {
		g = h.group + "." + name
	}
	return &teeHandler{inner: h.inner.WithGroup(name), rec: h.rec, attrs: h.attrs, group: g}
}
