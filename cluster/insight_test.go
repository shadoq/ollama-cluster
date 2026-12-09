package cluster

import (
	"errors"
	"testing"
	"time"
)

func TestWaitAndQueued(t *testing.T) {
	a := NewActivity()
	id := a.Begin(Request{Model: "m"})
	a.Wait(id, true)
	if a.Waiting() != 1 {
		t.Fatal("request not waiting")
	}
	time.Sleep(10 * time.Millisecond)
	snap := a.Snapshot()
	if !snap.InFlight[0].Waiting || snap.InFlight[0].Queued < 10*time.Millisecond {
		t.Fatalf("in flight: %+v", snap.InFlight[0])
	}
	a.Wait(id, false)
	a.Wait(0, true) // no id: ignored
	if a.Waiting() != 0 {
		t.Fatal("request still waiting")
	}
	a.End(id, 200, 0, Tokens{PromptTokens: 100, GenTokens: 20})
	r := a.Snapshot().Recent[0]
	if r.Waiting || r.Queued < 10*time.Millisecond {
		t.Fatalf("done: %+v", r)
	}
	h := a.History(time.Hour)
	var st *ModelStats
	for _, b := range h.Buckets {
		if m := b.Models["m"]; m != nil {
			st = m
		}
	}
	if st == nil || st.MaxTokens != 120 || st.AvgQueued < 0.01 {
		t.Fatalf("bucket: %+v", st)
	}

	// ended while waiting (the client went away)
	id = a.Begin(Request{Model: "m"})
	a.Wait(id, true)
	time.Sleep(2 * time.Millisecond)
	a.End(id, 499, 0, Tokens{})
	if r := a.Snapshot().Recent[0]; r.Waiting || r.Queued <= 0 {
		t.Fatalf("ended while waiting: %+v", r)
	}
}

func TestLoadEvents(t *testing.T) {
	a := NewActivity()
	ok := a.LoadBegin(LoadEvent{Model: "m", Placement: "worker", Reason: "balancer"})
	bad := a.LoadBegin(LoadEvent{Model: "n", Placement: "here"})
	if l := a.Snapshot().Loads; len(l) != 2 || !l[0].Running || l[0].Model != "n" {
		t.Fatalf("loads: %+v", l)
	}
	a.LoadContext(ok, 8192)
	time.Sleep(2 * time.Millisecond)
	a.LoadEnd(ok, nil)
	a.LoadEnd(bad, errors.New("out of memory"))
	a.LoadEnd(bad, nil) // ended once
	l := a.Snapshot().Loads
	if l[1].Running || l[1].Context != 8192 || l[1].Error != "" || l[1].Duration <= 0 {
		t.Fatalf("ok load: %+v", l[1])
	}
	if l[0].Error != "out of memory" {
		t.Fatalf("failed load: %+v", l[0])
	}
	for i := 0; i < keepLoads+5; i++ {
		a.LoadBegin(LoadEvent{Model: "x"})
	}
	if n := len(a.Snapshot().Loads); n != keepLoads {
		t.Fatalf("%d loads kept", n)
	}
}

func TestParseCPU(t *testing.T) {
	idle, total, ok := parseCPU("cpu  100 0 50 800 50 0 0 0 7 0\ncpu0 1 2 3 4\n")
	if !ok || idle != 850 || total != 1000 {
		t.Fatalf("idle %d total %d ok %v", idle, total, ok)
	}
	if _, _, ok := parseCPU("intr 1 2 3"); ok {
		t.Fatal("no cpu line parsed")
	}
}

func TestDownsampleCPUAndLink(t *testing.T) {
	now := time.Now()
	samples := []Sample{
		{T: now, Machines: []MachineSample{{Name: "h", Util: -1, CPU: 10}}, Link: &LinkSample{Rx: 100, Tx: 10}, Waiting: 1},
		{T: now.Add(time.Second), Machines: []MachineSample{{Name: "h", Util: -1, CPU: 30}}, Waiting: 3},
		{T: now.Add(2 * time.Second), Machines: []MachineSample{{Name: "h", Util: -1, CPU: -1}}, Link: &LinkSample{Rx: 300, Tx: 30}},
	}
	out := downsample(samples, now, time.Minute)
	if len(out) != 1 {
		t.Fatalf("%d samples", len(out))
	}
	s := out[0]
	if s.Machines[0].CPU != 20 || s.Link == nil || s.Link.Rx != 200 || s.Link.Tx != 20 || s.Waiting != 3 {
		t.Fatalf("merged: %+v link %+v", s, s.Link)
	}
}
