package cluster

import (
	"bytes"
	"log/slog"
	"strings"
	"testing"
	"time"
)

func TestActivityKeepsTheLast(t *testing.T) {
	a := NewActivity()
	for i := 0; i < keepRequests+10; i++ {
		id := a.Begin(Request{Method: "POST", Path: "/api/generate"})
		a.SetModel(id, "m")
		a.End(id, 200, 1, Tokens{GenTokens: 10, GenDuration: time.Second})
	}
	open := a.Begin(Request{Method: "POST", Path: "/api/chat", Model: "big"})
	s := a.Snapshot()
	if s.Total != keepRequests+10 || len(s.Recent) != keepRequests || s.ByModel["m"] != keepRequests+10 {
		t.Fatalf("total %d, recent %d, by model %v", s.Total, len(s.Recent), s.ByModel)
	}
	if len(s.InFlight) != 1 || s.InFlight[0].ID != open || s.InFlight[0].Model != "big" {
		t.Fatalf("in flight: %+v", s.InFlight)
	}
	if s.Recent[0].ID < s.Recent[1].ID {
		t.Fatal("recent requests are not newest first")
	}
	a.End(open, 500, 0, Tokens{})
	if a.Snapshot().Errors != 1 {
		t.Fatal("server error not counted")
	}
}

func TestTeeHandler(t *testing.T) {
	var out bytes.Buffer
	rec := NewActivity()
	l := slog.New(&teeHandler{inner: slog.NewTextHandler(&out, &slog.HandlerOptions{Level: slog.LevelWarn}), rec: rec})

	l.Debug("hidden")
	l.With("worker", "gx10").WithGroup("g").Info("cluster worker available", "endpoint", "10.100.48.2:50052")
	l.Warn("cluster worker skipped")

	log := rec.Snapshot().Log
	if len(log) != 2 || log[0].Level != "WARN" || log[1].Message != "cluster worker available" {
		t.Fatalf("log: %+v", log)
	}
	if log[1].Attrs != "worker=gx10 g.endpoint=10.100.48.2:50052" {
		t.Fatalf("attrs: %q", log[1].Attrs)
	}
	// the inner handler keeps its own level
	if strings.Contains(out.String(), "available") || !strings.Contains(out.String(), "skipped") {
		t.Fatalf("inner output: %s", out.String())
	}
}

func TestHistory(t *testing.T) {
	a := NewActivity()
	now := time.Now()
	for i := 0; i < 720; i++ { // one hour of samples
		ts := now.Add(-time.Hour + time.Duration(i)*SampleInterval)
		util := 20.0
		if i%2 == 1 {
			util = 40
		}
		a.samples = append(a.samples, Sample{
			T:        ts,
			Machines: []MachineSample{{Name: "this machine", Used: 10, Total: 100, Util: util}, {Name: "w", Used: 30, Total: 100, Util: -1}},
			InFlight: i % 3,
			Active:   map[string]int{"m": i % 3},
			Loaded:   map[string]uint64{"m": 5},
		})
	}
	for i := 0; i < 30; i++ {
		a.done = append(a.done, Request{Start: now.Add(-time.Duration(i) * time.Minute), Model: "m", Status: 200, Duration: 2 * time.Second, Tokens: Tokens{GenTokens: 100, GenDuration: time.Second}})
	}
	a.done = append(a.done, Request{Start: now.Add(-2 * time.Minute), Model: "other", Status: 500, Duration: time.Second, Tokens: Tokens{GenTokens: 50}})
	// a generation time measured wrong (500 tokens in 10 ms) is left out of the speed
	a.done = append(a.done, Request{Start: now.Add(-3 * time.Minute), Model: "m", Status: 200, Duration: time.Second, Tokens: Tokens{GenTokens: 500, GenDuration: 10 * time.Millisecond}})

	h := a.History(time.Hour)
	if h.SampleStep != 10 || len(h.Samples) < 355 || len(h.Samples) > 361 {
		t.Fatalf("step %d, %d samples", h.SampleStep, len(h.Samples))
	}
	s := h.Samples[len(h.Samples)/2]
	if s.Machines[0].Util != 30 || s.Machines[1].Util != -1 || s.Machines[0].Used != 10 || s.InFlight != 2 && s.InFlight != 1 {
		t.Fatalf("merged sample: %+v", s)
	}
	if h.BucketStep != 60 || len(h.Buckets) != 61 {
		t.Fatalf("bucket step %d, %d buckets", h.BucketStep, len(h.Buckets))
	}
	var reqs, errs int
	var speed float64
	for _, b := range h.Buckets {
		for name, m := range b.Models {
			reqs += m.Requests
			errs += m.Errors
			if name == "m" && m.TokPerSec > 0 {
				if m.TokPerSec != 100 {
					t.Fatalf("speed %v, want 100 (implausible request counted?)", m.TokPerSec)
				}
				speed = m.TokPerSec
			}
			if name == "other" && (m.TokPerSec != 0 || m.GenTokens != 50) {
				t.Fatalf("speed without generation time: %+v", m)
			}
		}
	}
	if reqs != 32 || errs != 1 || speed != 100 {
		t.Fatalf("requests %d, errors %d, speed %v", reqs, errs, speed)
	}
	if len(h.Models) != 2 || h.Models[0] != "m" {
		t.Fatalf("models: %v", h.Models)
	}

	// a short range keeps only its own part
	if h := a.History(5 * time.Minute); len(h.Samples) == 0 || h.Samples[0].T.Before(now.Add(-5*time.Minute)) {
		t.Fatalf("short range: %d samples", len(h.Samples))
	}
}

func TestPrefillSpeed(t *testing.T) {
	a := NewActivity()
	end := func(runs ...Run) {
		id := a.Begin(Request{Method: "POST", Path: "/v1/chat/completions", Model: "m"})
		for _, r := range runs {
			a.AddRun(id, r)
		}
		a.End(id, 200, 1, Tokens{PromptTokens: 7, GenTokens: 7})
	}
	// two runs of the model for one request: the work adds up, the prompt is the longer one
	end(Run{Reason: "stop", Place: "split", Context: 4096, Tokens: Tokens{PromptTokens: 1000, PrefillTokens: 1000, PromptDuration: time.Second, GenTokens: 10, GenDuration: time.Second, DraftTokens: 8, DraftAccepted: 2}},
		Run{Reason: "length", Place: "here", Context: 8192, Tokens: Tokens{PromptTokens: 1500, CachedTokens: 1000, PrefillTokens: 500, PromptDuration: 500 * time.Millisecond, GenTokens: 20, GenDuration: time.Second, DraftTokens: 2, DraftAccepted: 2}})
	// a prompt from the cache: 1 token in 20 ms is no speed
	end(Run{Tokens: Tokens{PromptTokens: 1500, CachedTokens: 1499, PrefillTokens: 1, PromptDuration: 20 * time.Millisecond, GenTokens: 5, GenDuration: time.Second}})
	// nothing measured: the counts of the response stay
	end()
	a.AddRun(0, Run{Tokens: Tokens{GenTokens: 1}})

	r := a.Snapshot().Recent
	if r[0].PromptTokens != 7 || r[0].GenTokens != 7 || r[0].PrefillTokens != 0 {
		t.Fatalf("not measured: %+v", r[0].Tokens)
	}
	want := Tokens{PromptTokens: 1500, CachedTokens: 1000, PrefillTokens: 1500, PromptDuration: 1500 * time.Millisecond, GenTokens: 30, GenDuration: 2 * time.Second, DraftTokens: 10, DraftAccepted: 4}
	if r[2].Tokens != want {
		t.Fatalf("measured: %+v, want %+v", r[2].Tokens, want)
	}
	if r[2].Reason != "length" || r[2].Place != "here" || r[2].Context != 8192 {
		t.Fatalf("the last run: %+v", r[2])
	}
	for _, b := range a.History(time.Minute).Buckets {
		if m := b.Models["m"]; m != nil && m.PrefillPerSec != 1000 {
			t.Fatalf("prefill speed %v, want 1000", m.PrefillPerSec)
		}
	}
}

func TestRequestInsight(t *testing.T) {
	a := NewActivity()

	// waited 10 s, the last 4 of them for the load of the model
	id := a.Begin(Request{Model: "m", Start: time.Now().Add(-20 * time.Second), Details: &RequestDetails{UserAgent: strings.Repeat("x", 2*maxField), BodyBytes: 9}})
	a.Describe(id, RequestDetails{Messages: 3})
	a.Wait(id, true)
	a.inFlight[id].waitAt = time.Now().Add(-10 * time.Second)
	a.loads = append(a.loads,
		LoadEvent{Model: "m:latest", Start: time.Now().Add(-time.Hour), Duration: time.Second},
		LoadEvent{Model: "m:latest", Start: time.Now().Add(-4 * time.Second), Duration: 4 * time.Second},
		LoadEvent{Model: "other", Start: time.Now().Add(-9 * time.Second), Duration: time.Second})
	a.Wait(id, false)
	a.AddRun(id, Run{Reason: "stop", Tokens: Tokens{GenTokens: 5, GenDuration: 6 * time.Second}})
	a.SetResult(id, ReasonToolCalls, time.Hour)
	a.End(id, 200, 1, Tokens{})

	near := func(got, want time.Duration) bool { return (got - want).Abs() < 500*time.Millisecond }
	r := a.Snapshot().Recent[0]
	if !near(r.Queued, 10*time.Second) || !near(r.Loading, 4*time.Second) || !near(r.FirstToken, 14*time.Second) {
		t.Fatalf("queued %s, loading %s, first token %s", r.Queued, r.Loading, r.FirstToken)
	}
	if r.Reason != ReasonToolCalls {
		t.Fatalf("reason %q, the runner's must not hide the tool call", r.Reason)
	}
	if d := r.Details; d == nil || !d.Known || d.Messages != 3 || d.BodyBytes != 9 || len(d.UserAgent) > maxField+3 {
		t.Fatalf("details: %+v", r.Details)
	}

	// not measured by a runner: the response tells
	id = a.Begin(Request{Model: "mlx"})
	a.SetResult(id, "stop", time.Second)
	a.End(id, 200, 1, Tokens{})
	if r := a.Snapshot().Recent[0]; r.Reason != "stop" || r.FirstToken != time.Second {
		t.Fatalf("from the response: %+v", r)
	}

	// details are kept for the listed requests only
	for range keepRequests {
		a.End(a.Begin(Request{Details: &RequestDetails{}}), 200, 0, Tokens{})
	}
	if a.done[0].Details != nil || a.done[len(a.done)-keepRequests].Details == nil {
		t.Fatal("details of old requests not dropped, or of a listed one missing")
	}
}

func TestParseGPU(t *testing.T) {
	g := parseGPU("10, 50, 20.5\n30, 60, [N/A]\n")
	if g == nil || g.Util != 20 || g.Temperature != 60 || g.Power != 20.5 {
		t.Fatalf("%+v", g)
	}
	if parseGPU("") != nil {
		t.Fatal("empty output")
	}
}
