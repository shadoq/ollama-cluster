package clustercmd

import (
	"bytes"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	modelpkg "github.com/ollama/ollama/types/model"
)

func TestParseThinkSpec(t *testing.T) {
	for _, spec := range []string{"", "all", " all "} {
		if levels, err := parseThinkSpec(spec); err != nil || levels != nil {
			t.Fatalf("parseThinkSpec(%q) = %v, %v; want nil, nil", spec, levels, err)
		}
	}
	levels, err := parseThinkSpec("off, High,true,low,on")
	if err != nil {
		t.Fatal(err)
	}
	var labels []string
	for _, l := range levels {
		labels = append(labels, l.label)
	}
	if got := strings.Join(labels, ","); got != "off,high,on,low" {
		t.Fatalf("labels = %s, want off,high,on,low (lower case, true = on, no duplicates)", got)
	}
	if levels[0].value != false || levels[1].value != "high" || levels[2].value != true {
		t.Fatalf("values = %v", levels)
	}
	for _, bad := range []string{"all,low", ","} {
		if _, err := parseThinkSpec(bad); err == nil {
			t.Errorf("parseThinkSpec(%q) must fail", bad)
		}
	}
}

func TestThinkLevels(t *testing.T) {
	thinking := []modelpkg.Capability{modelpkg.CapabilityCompletion, modelpkg.CapabilityThinking}
	gptOSS := api.ShowResponse{Capabilities: thinking, Thinking: &modelpkg.Thinking{Values: []any{"low", "medium", "high"}, Default: "medium"}}
	qwen4 := api.ShowResponse{Capabilities: thinking, Thinking: &modelpkg.Thinking{Values: []any{false, "low", "high", "xhigh"}, Default: "high"}}
	onOff := api.ShowResponse{Capabilities: thinking} // thinking without advertised values
	plain := api.ShowResponse{Capabilities: []modelpkg.Capability{modelpkg.CapabilityCompletion}}

	labels := func(ls []thinkLevel) string {
		var s []string
		for _, l := range ls {
			s = append(s, l.label)
		}
		return strings.Join(s, ",")
	}
	cases := []struct {
		spec        string
		show        api.ShowResponse
		want, skips string
	}{
		{"all", gptOSS, "low,medium,high", ""},
		{"all", qwen4, "off,low,high,xhigh", ""},
		{"all", onOff, "off,on", ""},
		{"all", plain, "no thinking", ""},
		{"off,low,high", gptOSS, "low,high", "off"},
		{"off,medium,xhigh", qwen4, "off,xhigh", "medium"},
		{"high", onOff, "", "high"},
		{"off,on", plain, "no thinking", ""},
	}
	for _, c := range cases {
		levels, skipped := thinkLevels(c.spec, c.show)
		if got := labels(levels); got != c.want {
			t.Errorf("thinkLevels(%q) = %q, want %q", c.spec, got, c.want)
		}
		if got := strings.Join(skipped, ","); got != c.skips {
			t.Errorf("thinkLevels(%q) skipped %q, want %q", c.spec, got, c.skips)
		}
	}
	if levels, _ := thinkLevels("all", plain); levels[0].value != nil {
		t.Fatal("a model without thinking must get no think field")
	}
}

func TestLastNumber(t *testing.T) {
	cases := map[string]int{
		"37 * 43 = 1591":                         1591,
		"The answer is **1,591**.":               1591,
		"Step 1: 60 marbles.\nStep 2: 60-17\n43": 43,
		"The ball costs 0.05 dollars, i.e. 5":    5,
		"It is Friday, day 5.":                   5,
		"Answer: -3":                             -3,
	}
	for in, want := range cases {
		if got, ok := lastNumber(in); !ok || got != want {
			t.Errorf("lastNumber(%q) = %d, %v; want %d", in, got, ok, want)
		}
	}
	if _, ok := lastNumber("no digits here"); ok {
		t.Error("lastNumber of text without digits must report none")
	}
}

func TestThinkTasksHaveTheirAnswers(t *testing.T) {
	// the expected answers are part of the benchmark: check the arithmetic
	if thinkTasks[1].answer != 37*43 || thinkTasks[2].answer != 3*4*5-17 || thinkTasks[5].answer != (3+100)%7 {
		t.Fatal("a task's expected answer is wrong")
	}
}

func TestPrintThinkAndSummary(t *testing.T) {
	think := []thinkRun{
		{level: "off", mode: modeHere, skipped: []string{"medium"}, tasks: []thinkTaskRun{
			{task: 0, got: "8", thinkTokens: 0, answerTokens: 10, toAnswer: time.Second, total: 2 * time.Second, tgRate: 50},
			{task: 1, got: "1591", correct: true, answerTokens: 20, toAnswer: time.Second, total: 2 * time.Second, tgRate: 60},
		}},
		{level: "high", mode: modeHere, tasks: []thinkTaskRun{
			{task: 0, got: "9", correct: true, thinkTokens: 300, answerTokens: 10, toAnswer: 5 * time.Second, total: 6 * time.Second, tgRate: 55},
			{task: 1, correct: false, truncated: true, thinkTokens: 8192, total: 150 * time.Second, tgRate: 55},
		}},
	}
	var out bytes.Buffer
	printThink(&out, think)
	got := out.String()
	for _, want := range []string{"warm on this machine", "off", "1/2", "4246", "does not offer the level(s) medium",
		"off wrong: task 1: 8, want 9", "high: 1 task(s) hit --think-max-tokens", "task 2: no number, want 1591"} {
		if !strings.Contains(got, want) {
			t.Errorf("printThink lacks %q:\n%s", want, got)
		}
	}

	results := []modelBench{
		{model: "a:1b", size: 1 << 30, runs: []benchRun{
			{mode: modeHere, cold: true, tg: []float64{10}},
			{mode: modeHere, tg: []float64{40, 42}},
			{mode: modeTensor, tg: []float64{60}},
		}, think: think},
		{model: "b:2b", err: errors.New("no such model\ndetails")},
	}
	out.Reset()
	printBenchSummary(&out, 128, results)
	got = out.String()
	for _, want := range []string{"tg128 t/s warm", "41.0", "60.0", "off 1/2 0 · high 1/2 4246", "b:2b", "no such model"} {
		if !strings.Contains(got, want) {
			t.Errorf("summary lacks %q:\n%s", want, got)
		}
	}
	if strings.Contains(got, "details") {
		t.Errorf("summary prints only the first line of an error:\n%s", got)
	}

	res := results[0].export("hw", "b1", 512, 128)
	if res.Size != 1<<30 || len(res.Thinking) != 2 || res.Thinking[1].Truncated != 1 || res.Thinking[0].Correct != 1 ||
		res.Thinking[0].Details[0].Want != 9 || res.Thinking[0].Skipped[0] != "medium" {
		t.Fatalf("export = %+v", res)
	}
}
