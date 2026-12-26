package server

import (
	"bytes"
	"context"
	"net/http"
	"regexp"
	"strconv"
	"sync"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/cluster"
	"github.com/ollama/ollama/types/model"
)

// ClusterHistoryHandler returns the load and the requests of the last
// ?minutes= (default 60, at most two days).
func (s *Server) ClusterHistoryHandler(c *gin.Context) {
	minutes, err := strconv.Atoi(c.DefaultQuery("minutes", "60"))
	if err != nil || minutes < 1 {
		minutes = 60
	}
	minutes = min(minutes, 48*60)
	c.JSON(http.StatusOK, cluster.Recorder.History(time.Duration(minutes)*time.Minute))
}

var samplerOnce sync.Once

// linkPrev are the link counters of the previous sample.
var linkPrev struct {
	at     time.Time
	rx, tx uint64
}

// linkRate is the traffic on the link with the local address addr since the
// previous sample, nil on the first sample or when it cannot be read.
func linkRate(addr string, now time.Time) *cluster.LinkSample {
	if addr == "" {
		return nil
	}
	rx, tx, ok := cluster.LinkCounters(addr)
	if !ok {
		return nil
	}
	prev := linkPrev
	linkPrev.at, linkPrev.rx, linkPrev.tx = now, rx, tx
	dt := now.Sub(prev.at).Seconds()
	if prev.at.IsZero() || dt <= 0 || rx < prev.rx || tx < prev.tx {
		return nil
	}
	return &cluster.LinkSample{Rx: float64(rx-prev.rx) / dt, Tx: float64(tx-prev.tx) / dt}
}

// startClusterSampler records the load of the cluster every few seconds
// for the history charts of the /cluster page.
func (s *Server) startClusterSampler() {
	samplerOnce.Do(func() {
		go func() {
			t := time.NewTicker(cluster.SampleInterval)
			defer t.Stop()
			for range t.C {
				cluster.Recorder.AddSample(s.clusterSample(context.Background()))
			}
		}()
	})
}

func (s *Server) clusterSample(ctx context.Context) cluster.Sample {
	smp := cluster.Sample{T: time.Now()}

	here := cluster.MachineSample{Name: "this machine", Util: -1, CPU: cluster.ReadCPU()}
	if total, avail, ok := cluster.SystemMemory(); ok {
		here.Total, here.Used = total, total-avail
	}
	if g := cluster.ReadGPU(ctx); g != nil {
		here.Util, here.Temp, here.Power = g.Util, g.Temperature, g.Power
	}
	smp.Machines = append(smp.Machines, here)

	if cfg, err := cluster.LoadConfig(); err == nil && len(cfg.ActiveWorkers()) > 0 {
		smp.Link = linkRate(cfg.ActiveWorkers()[0].LocalAddr, smp.T)
		ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
		for _, c := range cluster.CheckWorkers(ctx, cfg) {
			m := cluster.MachineSample{Name: c.Worker.Label(), Util: -1, CPU: -1}
			if c.Status != nil {
				if c.Status.CPU != 0 {
					m.CPU = c.Status.CPU
				}
				for _, d := range c.Status.Devices {
					m.Total += d.TotalMemory
					m.Used += d.TotalMemory - min(d.FreeMemory, d.TotalMemory)
				}
				if g := c.Status.GPU; g != nil {
					m.Util, m.Temp, m.Power = g.Util, g.Temperature, g.Power
				}
			}
			smp.Machines = append(smp.Machines, m)
		}
		cancel()
	}

	smp.InFlight, smp.Active = cluster.Recorder.InFlightByModel()
	smp.Waiting = cluster.Recorder.Waiting()
	if len(smp.Active) == 0 {
		smp.Active = nil
	}

	if s.sched != nil {
		s.sched.loadedMu.Lock()
		refs := make([]*runnerRef, 0, len(s.sched.loaded))
		for _, r := range s.sched.loaded {
			refs = append(refs, r)
		}
		s.sched.loadedMu.Unlock()
		for _, r := range refs {
			// a loading model holds refMu until it runs, which can take
			// minutes; the sample goes on without it
			if !r.refMu.TryLock() {
				continue
			}
			name := r.modelKey
			if m := r.model.Load(); m != nil {
				name = model.ParseName(m.ShortName).DisplayShortest()
			}
			size := r.totalSize
			r.refMu.Unlock()
			if smp.Loaded == nil {
				smp.Loaded = map[string]uint64{}
			}
			smp.Loaded[name] = size
		}
	}
	return smp
}

// tailWriter keeps the end of a response, where generation endpoints put
// their token counts (the last chunk of a stream, or the end of one JSON).
type tailWriter struct {
	gin.ResponseWriter
	tail []byte

	// writes, first and last time data was written: for a stream the time
	// between the first and the last chunk is the generation time
	writes      int
	first, last time.Time

	// toolCalls is set once a chunk carries a tool call
	toolCalls bool
}

// toolCallMarks start a tool call in the Ollama and OpenAI, the Anthropic and
// the Responses API. Quotes in generated text are escaped, so text cannot
// contain them.
var toolCallMarks = [][]byte{[]byte(`"tool_calls":[{`), []byte(`"type":"tool_use"`), []byte(`"type":"function_call"`)}

var endReason = regexp.MustCompile(`"(?:done_reason|finish_reason|stop_reason)":\s*"([a-z_]+)"`)

// reason is why the generation ended, in the words of the Ollama API; empty
// for responses that generate nothing.
func (w *tailWriter) reason(canceled bool) string {
	all := endReason.FindAllSubmatch(w.tail, -1)
	switch {
	case w.toolCalls:
		return cluster.ReasonToolCalls
	case len(all) == 0 && canceled:
		return "canceled"
	case len(all) == 0:
		return ""
	}
	switch r := string(all[len(all)-1][1]); r {
	case "end_turn", "stop_sequence":
		return "stop"
	case "max_tokens":
		return "length"
	default:
		return r
	}
}

// firstToken is the time to the first chunk of a stream, 0 for a response
// sent at once.
func (w *tailWriter) firstToken(start time.Time) time.Duration {
	if w.writes <= 2 {
		return 0
	}
	return w.first.Sub(start)
}

// tokens returns the token counts of the response. When the response does
// not report the generation time (OpenAI-compatible endpoints) and was
// streamed token by token, the time from the first to the last chunk stands
// in for it. A stream of a few chunks for many tokens (tool calls and
// thinking sent at once at the end) tells nothing about the speed: its
// tokens arrive in milliseconds, which once showed as 10000 tokens/s.
func (w *tailWriter) tokens() cluster.Tokens {
	t := tokensFrom(w.tail)
	if t.GenTokens > 0 && t.GenDuration == 0 && w.writes > 2 && w.writes*streamTokensPerChunk >= t.GenTokens {
		t.GenDuration = w.last.Sub(w.first)
	}
	return t
}

// streamTokensPerChunk is how many tokens one chunk of a stream may carry
// on average for the chunk times to measure the generation.
const streamTokensPerChunk = 4

const tailSize = 4 << 10

func (w *tailWriter) Write(b []byte) (int, error) {
	w.keep(b)
	return w.ResponseWriter.Write(b)
}

func (w *tailWriter) WriteString(s string) (int, error) {
	w.keep([]byte(s))
	return w.ResponseWriter.WriteString(s)
}

func (w *tailWriter) keep(b []byte) {
	now := time.Now()
	if w.writes == 0 {
		w.first = now
	}
	w.writes++
	w.last = now
	for i := 0; i < len(toolCallMarks) && !w.toolCalls; i++ {
		w.toolCalls = bytes.Contains(b, toolCallMarks[i])
	}
	if len(b) >= tailSize {
		w.tail = append(w.tail[:0], b[len(b)-tailSize:]...)
		return
	}
	w.tail = append(w.tail, b...)
	if len(w.tail) > 2*tailSize {
		w.tail = append(w.tail[:0], w.tail[len(w.tail)-tailSize:]...)
	}
}

var (
	// Ollama API: /api/generate, /api/chat
	evalCount       = regexp.MustCompile(`"eval_count":\s*(\d+)`)
	evalDuration    = regexp.MustCompile(`"eval_duration":\s*(\d+)`)
	promptEvalCount = regexp.MustCompile(`"prompt_eval_count":\s*(\d+)`)
	promptCached    = regexp.MustCompile(`"prompt_eval_cached_count":\s*(\d+)`)
	promptDuration  = regexp.MustCompile(`"prompt_eval_duration":\s*(\d+)`)
	// OpenAI-compatible API: /v1/chat/completions, /v1/completions, /v1/responses
	completionTokens = regexp.MustCompile(`"(?:completion_tokens|output_tokens)":\s*(\d+)`)
	promptTokens     = regexp.MustCompile(`"(?:prompt_tokens|input_tokens)":\s*(\d+)`)
)

// tokensFrom reads the token counts from the end of a response. The runner
// reports them for models on llama-server (cluster.Activity.AddRun); this is
// for the rest, e.g. MLX and cloud models.
func tokensFrom(tail []byte) cluster.Tokens {
	last := func(re *regexp.Regexp) int {
		all := re.FindAllSubmatch(tail, -1)
		if len(all) == 0 {
			return 0
		}
		n, _ := strconv.Atoi(string(all[len(all)-1][1]))
		return n
	}
	var t cluster.Tokens
	if n := last(evalCount); n > 0 {
		t.GenTokens = n
		t.GenDuration = time.Duration(last(evalDuration))
		t.PromptTokens = last(promptEvalCount)
		t.CachedTokens = min(last(promptCached), t.PromptTokens)
		if d := last(promptDuration); d > 0 {
			t.PromptDuration = time.Duration(d)
			t.PrefillTokens = t.PromptTokens - t.CachedTokens
		}
		return t
	}
	t.GenTokens = last(completionTokens)
	t.PromptTokens = last(promptTokens)
	return t
}
