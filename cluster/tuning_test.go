package cluster

import (
	"encoding/json"
	"strings"
	"testing"
)

func intp(n int) *int { return &n }

func TestTuningFor(t *testing.T) {
	c := &Config{Tuning: map[string]Tuning{
		"qwen4":       {Draft: intp(0)},
		"gpt-oss:20b": {Parallel: 1},
	}}
	for _, tt := range []struct {
		model string
		ok    bool
	}{
		{"qwen4", true},
		{"qwen4:latest", true},
		{"gpt-oss:20b", true},
		{"gpt-oss:120b", false},
		{"gpt-oss", false},
	} {
		if _, ok := c.TuningFor(tt.model); ok != tt.ok {
			t.Errorf("TuningFor(%q) found = %v, want %v", tt.model, ok, tt.ok)
		}
	}
	var none *Config
	if _, ok := none.TuningFor("qwen4"); ok {
		t.Error("nil config has a profile")
	}
}

func TestSetTuningKeepsKeyAndRemovesEmpty(t *testing.T) {
	c := &Config{Tuning: map[string]Tuning{"qwen4": {Draft: intp(0)}}}
	c.SetTuning("qwen4:latest", Tuning{Draft: intp(2)})
	if len(c.Tuning) != 1 || *c.Tuning["qwen4"].Draft != 2 {
		t.Fatalf("profile stored under another key: %+v", c.Tuning)
	}
	c.SetTuning("qwen4", Tuning{})
	if c.Tuning != nil {
		t.Fatalf("empty profile kept: %+v", c.Tuning)
	}
}

func TestTuningValidate(t *testing.T) {
	for _, tt := range []struct {
		t   Tuning
		err string
	}{
		{Tuning{Draft: intp(0), CPUMoE: true, MoECacheMiB: 9000}, ""},
		{Tuning{Draft: intp(-1)}, "draft"},
		{Tuning{Parallel: -1}, "parallel"},
		{Tuning{Parallel: MaxTuneParallel + 1}, "parallel"},
		{Tuning{MoECacheMiB: 9000}, "cpu_moe"},
	} {
		err := tt.t.Validate()
		if tt.err == "" && err != nil {
			t.Errorf("%+v: %v", tt.t, err)
		}
		if tt.err != "" && (err == nil || !strings.Contains(err.Error(), tt.err)) {
			t.Errorf("%+v: error %v, want one about %s", tt.t, err, tt.err)
		}
	}
	c := &Config{Tuning: map[string]Tuning{"m": {MoECacheMiB: 1}}}
	if err := c.Validate(); err == nil || !strings.Contains(err.Error(), "model m") {
		t.Fatalf("Config.Validate = %v, want the bad profile named", err)
	}
}

func TestTuningJSON(t *testing.T) {
	// a cluster.json written before profiles existed still loads
	var old Config
	if err := json.Unmarshal([]byte(`{"policy":"auto","models":{"a":"here"}}`), &old); err != nil {
		t.Fatal(err)
	}
	if old.Tuning != nil || old.Models["a"] != PlaceHere {
		t.Fatalf("old config = %+v", old)
	}

	// draft 0 survives a round trip: it is not the same as no draft setting
	c := Config{Tuning: map[string]Tuning{"q": {Draft: intp(0), CPUMoE: true, MoECacheMiB: 9000}}}
	data, err := json.Marshal(c)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"draft":0`) {
		t.Fatalf("draft 0 lost: %s", data)
	}
	var back Config
	if err := json.Unmarshal(data, &back); err != nil {
		t.Fatal(err)
	}
	got := back.Tuning["q"]
	if got.Draft == nil || *got.Draft != 0 || !got.CPUMoE || got.MoECacheMiB != 9000 {
		t.Fatalf("round trip = %+v", got)
	}
}

func TestTuningString(t *testing.T) {
	if s := (Tuning{}).String(); s != "model defaults" {
		t.Errorf("empty = %q", s)
	}
	s := Tuning{Draft: intp(0), Parallel: 1, CPUMoE: true, MoECacheMiB: 9000}.String()
	for _, want := range []string{"draft 0", "parallel 1", "experts in RAM", "9000 MiB"} {
		if !strings.Contains(s, want) {
			t.Errorf("%q lacks %q", s, want)
		}
	}
}

func TestSetTuningKeepsMeasuredRecord(t *testing.T) {
	// a measurement that chose only the placement keeps its record
	c := &Config{}
	c.SetTuning("big", Tuning{Tuned: &TuneRecord{Place: "tensor", TG: 20}})
	if got, ok := c.TuningFor("big"); !ok || got.Tuned == nil || got.Tuned.Place != "tensor" {
		t.Fatalf("record lost: %+v", c.Tuning)
	}
	c.SetTuning("big", Tuning{})
	if c.Tuning != nil {
		t.Fatalf("cleared profile kept: %+v", c.Tuning)
	}
}
