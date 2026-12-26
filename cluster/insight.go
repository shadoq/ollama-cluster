package cluster

import (
	"context"
	"strings"
	"time"
)

// --- requests waiting for their model ----------------------------------------

type requestIDKey struct{}

// WithRequestID tags a request context with its id in Recorder, so the
// scheduler can tell how long the request waits for its model.
func WithRequestID(ctx context.Context, id uint64) context.Context {
	return context.WithValue(ctx, requestIDKey{}, id)
}

// RequestID is the id WithRequestID put in ctx, 0 when there is none.
func RequestID(ctx context.Context) uint64 {
	id, _ := ctx.Value(requestIDKey{}).(uint64)
	return id
}

// Wait marks a request in flight as waiting for its model (true) or as
// having got it (false); the time in between adds to Queued.
func (a *Activity) Wait(id uint64, waiting bool) {
	if id == 0 {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	r, ok := a.inFlight[id]
	if !ok || r.Waiting == waiting {
		return
	}
	r.Waiting = waiting
	if waiting {
		r.waitAt = time.Now()
	} else {
		r.Queued += time.Since(r.waitAt)
		r.Loading += a.loadingLocked(r.Model, r.waitAt)
	}
}

// loadingLocked is how long the model was loading since the time from.
func (a *Activity) loadingLocked(model string, from time.Time) time.Duration {
	name := func(s string) string { return strings.ToLower(strings.TrimSuffix(s, ":latest")) }
	now := time.Now()
	var sum time.Duration
	for i := len(a.loads) - 1; i >= 0; i-- {
		l := a.loads[i]
		if name(l.Model) != name(model) {
			continue
		}
		end := now
		if !l.Running {
			end = l.Start.Add(l.Duration)
		}
		if !end.After(from) {
			break
		}
		start := l.Start
		if start.Before(from) {
			start = from
		}
		sum += end.Sub(start)
	}
	return sum
}

// waitingLocked counts the requests waiting for their model. a.mu must be held.
func (a *Activity) waitingLocked() int {
	n := 0
	for _, r := range a.inFlight {
		if r.Waiting {
			n++
		}
	}
	return n
}

// Waiting is how many requests wait for their model now.
func (a *Activity) Waiting() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.waitingLocked()
}

// ReasonToolCalls is the Reason of a request answered with a tool call.
const ReasonToolCalls = "tool_calls"

// Run is one run of a model for a request, as its runner reports it.
type Run struct {
	Tokens
	Reason  string
	Place   string
	Context int
}

// Describe adds what the client asked for to a request in flight.
func (a *Activity) Describe(id uint64, d RequestDetails) {
	a.mu.Lock()
	defer a.mu.Unlock()
	r, ok := a.inFlight[id]
	if !ok {
		return
	}
	if r.Details != nil {
		d.UserAgent, d.BodyBytes = r.Details.UserAgent, r.Details.BodyBytes
	}
	d.Known = true
	// a new value: snapshots share the old one
	r.Details = &d
}

// SetResult records how the response ended and, when the response shows it,
// the time to its first token. What the runner measured goes before it.
func (a *Activity) SetResult(id uint64, reason string, firstToken time.Duration) {
	a.mu.Lock()
	defer a.mu.Unlock()
	r, ok := a.inFlight[id]
	if !ok {
		return
	}
	r.Reason = clip(reason)
	if r.runs == 0 {
		r.FirstToken = firstToken
	}
}

// AddRun adds the token counts and times the runner measured for a request.
// They are used instead of the ones read from the response: the
// OpenAI-compatible and Anthropic endpoints leave the times out, and a stream
// without usage has no counts either. A request that runs the model more than
// once sums up the work; its prompt is the longest one, so that it can be
// compared with the context.
func (a *Activity) AddRun(id uint64, t Run) {
	if id == 0 {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	r, ok := a.inFlight[id]
	if !ok {
		return
	}
	if r.runs == 0 {
		// the run has just ended, its generation began with the first token
		r.FirstToken = max(time.Since(r.Start)-t.GenDuration, 0)
	}
	r.runs++
	r.Place, r.Context = t.Place, t.Context
	m := &r.measured
	m.Reason = t.Reason
	m.DraftTokens += t.DraftTokens
	m.DraftAccepted += t.DraftAccepted
	if t.PromptTokens >= m.PromptTokens {
		m.PromptTokens, m.CachedTokens = t.PromptTokens, t.CachedTokens
	}
	m.PrefillTokens += t.PrefillTokens
	m.PromptDuration += t.PromptDuration
	m.GenTokens += t.GenTokens
	m.GenDuration += t.GenDuration
}

// --- model loads ----------------------------------------------------------

// LoadEvent is one model load: where the scheduler put the model, why, and
// how long the load took.
type LoadEvent struct {
	ID    uint64    `json:"id"`
	Start time.Time `json:"start"`
	Model string    `json:"model"`

	// Placement is here, worker, split, tensor, cpu or mlx; Reason is the
	// decision of the scheduler in words.
	Placement string `json:"placement"`
	Reason    string `json:"reason,omitempty"`

	// Predicted is the memory the model was expected to take, Context the
	// context it was loaded with (0 when unknown).
	Predicted uint64 `json:"predicted,omitempty"`
	Context   int    `json:"context,omitempty"`

	// Running is set until the load ends; Duration is the time it took
	// (so far), Error why it failed.
	Running  bool          `json:"running,omitempty"`
	Duration time.Duration `json:"duration"`
	Error    string        `json:"error,omitempty"`
}

// LoadBegin records a model load that has started and returns its id.
func (a *Activity) LoadBegin(e LoadEvent) uint64 {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.nextLoad++
	e.ID = a.nextLoad
	e.Model, e.Reason = clip(e.Model), clip(e.Reason)
	if e.Start.IsZero() {
		e.Start = time.Now()
	}
	e.Running = true
	a.loads = append(a.loads, e)
	if len(a.loads) > keepLoads {
		a.loads = append([]LoadEvent(nil), a.loads[len(a.loads)-keepLoads:]...)
	}
	return e.ID
}

// LoadContext records the context a load got once llama-server chose it.
func (a *Activity) LoadContext(id uint64, ctx int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if e := a.loadLocked(id); e != nil && ctx > 0 {
		e.Context = ctx
	}
}

// LoadEnd records the end of a load; err is nil when the model runs.
func (a *Activity) LoadEnd(id uint64, err error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	e := a.loadLocked(id)
	if e == nil || !e.Running {
		return
	}
	e.Running = false
	e.Duration = time.Since(e.Start)
	if err != nil {
		e.Error = clip(err.Error())
	}
}

func (a *Activity) loadLocked(id uint64) *LoadEvent {
	for i := len(a.loads) - 1; i >= 0; i-- {
		if a.loads[i].ID == id {
			return &a.loads[i]
		}
	}
	return nil
}
