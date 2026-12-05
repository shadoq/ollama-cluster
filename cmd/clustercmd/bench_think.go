package clustercmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	modelpkg "github.com/ollama/ollama/types/model"
)

// thinkTask is a short problem with one integer answer. The tasks are easy
// for a model that reasons and catch a model that answers on the first
// impression, so they show what each thinking level costs and gives.
type thinkTask struct {
	prompt string
	answer int
}

const thinkAnswerFormat = " Give the final answer as a single number on the last line."

var thinkTasks = []thinkTask{
	{"A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left?", 9},
	{"What is 37 multiplied by 43?", 1591},
	{"A shop has 3 boxes. Each box holds 4 bags and each bag holds 5 marbles. The shop sells 17 marbles. How many marbles are left?", 43},
	{"How many times does the letter r appear in the word strawberry?", 3},
	{"A bat and a ball cost 110 cents in total. The bat costs 100 cents more than the ball. How many cents does the ball cost?", 5},
	{"Today is Wednesday. Which day of the week is it 100 days from today? Answer with the number of that day, where Monday is 1 and Sunday is 7.", 5},
}

// thinkLevel is one value of the request's think field; nil sends no think
// field at all (a model without thinking).
type thinkLevel struct {
	label string
	value any
}

var noThinking = thinkLevel{label: "no thinking"}

// parseThinkSpec parses --think: "" (no thinking tasks), "all", or a comma
// separated list such as off,on or off,low,high.
func parseThinkSpec(spec string) ([]thinkLevel, error) {
	spec = strings.TrimSpace(spec)
	if spec == "" || spec == "all" {
		return nil, nil
	}
	var levels []thinkLevel
	for _, s := range strings.Split(spec, ",") {
		s = strings.ToLower(strings.TrimSpace(s))
		var l thinkLevel
		switch s {
		case "":
			continue
		case "all":
			return nil, errors.New("--think: all cannot be combined with other levels")
		case "off", "false":
			l = thinkLevel{"off", false}
		case "on", "true":
			l = thinkLevel{"on", true}
		default:
			l = thinkLevel{s, s}
		}
		if !slices.ContainsFunc(levels, func(x thinkLevel) bool { return x.label == l.label }) {
			levels = append(levels, l)
		}
	}
	if len(levels) == 0 {
		return nil, errors.New("--think: no level given")
	}
	return levels, nil
}

// levelLabel names an advertised thinking value.
func levelLabel(v any) string {
	switch v := v.(type) {
	case bool:
		if v {
			return "on"
		}
		return "off"
	case string:
		return v
	}
	return fmt.Sprint(v)
}

// thinkLevels picks the levels to test for one model: the levels it offers
// (all) or those of the list it offers. The skipped ones of the list are
// returned for a note. A model without thinking is tested once, without
// a think field.
func thinkLevels(spec string, show api.ShowResponse) (levels []thinkLevel, skipped []string) {
	if !slices.Contains(show.Capabilities, modelpkg.CapabilityThinking) {
		return []thinkLevel{noThinking}, nil
	}
	offered := []any{false, true}
	if show.Thinking != nil && len(show.Thinking.Values) > 0 {
		offered = show.Thinking.Values
	}
	asked, _ := parseThinkSpec(spec)
	if asked == nil { // all
		for _, v := range offered {
			levels = append(levels, thinkLevel{levelLabel(v), v})
		}
		return levels, nil
	}
	for _, l := range asked {
		if slices.ContainsFunc(offered, func(v any) bool { return levelLabel(v) == l.label }) {
			levels = append(levels, l)
		} else {
			skipped = append(skipped, l.label)
		}
	}
	return levels, skipped
}

// thinkTaskRun is one task solved at one level.
type thinkTaskRun struct {
	task         int
	got          string // the number read from the answer, "" when none
	correct      bool
	truncated    bool // stopped at --think-max-tokens
	thinkTokens  int
	answerTokens int
	toAnswer     time.Duration // from the request to the first token of the answer
	total        time.Duration
	tgRate       float64
	err          error
}

// thinkRun is every task at one level.
type thinkRun struct {
	level   string
	mode    string
	skipped []string // levels of --think the model does not offer (on the first run only)
	tasks   []thinkTaskRun
	err     error
}

// lastNumber reads the last integer of an answer; "1,591" counts as 1591.
var numberRE = regexp.MustCompile(`-?\d[\d,]*`)

func lastNumber(s string) (int, bool) {
	all := numberRE.FindAllString(s, -1)
	for i := len(all) - 1; i >= 0; i-- {
		n, err := strconv.Atoi(strings.ReplaceAll(strings.TrimRight(all[i], ","), ",", ""))
		if err == nil {
			return n, true
		}
	}
	return 0, false
}

// thinkSuite solves every task at every level the model offers; the model is
// loaded in mode by then.
func (b *bencher) thinkSuite(ctx context.Context, mode string, s benchSettings, progress io.Writer) []thinkRun {
	var show api.ShowResponse
	if err := b.api.do(ctx, http.MethodPost, "/api/show", map[string]any{"model": b.model}, &show); err != nil {
		return []thinkRun{{level: "-", mode: mode, err: err}}
	}
	levels, skipped := thinkLevels(s.think, show)
	if len(levels) == 0 {
		fmt.Fprintf(progress, "- thinking: %s offers none of the levels %s\n", b.model, strings.Join(skipped, ", "))
		return []thinkRun{{level: "-", mode: mode, skipped: skipped, err: errors.New("the model offers none of the asked thinking levels")}}
	}
	var runs []thinkRun
	for i, l := range levels {
		if l.value == nil {
			fmt.Fprintf(progress, "- %d tasks (the model does not think) ...\n", len(thinkTasks))
		} else {
			fmt.Fprintf(progress, "- thinking %s, %d tasks ...\n", l.label, len(thinkTasks))
		}
		r := thinkRun{level: l.label, mode: mode}
		if i == 0 {
			r.skipped = skipped
		}
		for ti := range thinkTasks {
			t := b.thinkOnce(ctx, mode, l, ti, s.thinkMaxTokens)
			r.tasks = append(r.tasks, t)
			if t.err != nil {
				r.err = t.err
				break
			}
			if ctx.Err() != nil {
				break
			}
		}
		runs = append(runs, r)
		if ctx.Err() != nil {
			break
		}
	}
	return runs
}

// thinkOnce streams one chat request and counts the thinking and the answer
// tokens; streamed chunks carry about one token each, and the final count of
// the server is split between the two in that proportion.
func (b *bencher) thinkOnce(ctx context.Context, mode string, l thinkLevel, task, maxTokens int) thinkTaskRun {
	r := thinkTaskRun{task: task}
	req := map[string]any{
		"model":      b.model,
		"messages":   []map[string]string{{"role": "user", "content": thinkTasks[task].prompt + thinkAnswerFormat}},
		"stream":     true,
		"keep_alive": "10m",
		"options":    b.options(mode, maxTokens),
	}
	if l.value != nil {
		req["think"] = l.value
	}
	start := time.Now()
	var answer strings.Builder
	var thinkChunks, answerChunks int
	var final api.ChatResponse
	err := b.api.stream(ctx, http.MethodPost, "/api/chat", req, func(line json.RawMessage) error {
		var c api.ChatResponse
		if err := json.Unmarshal(line, &c); err != nil {
			return err
		}
		if c.Message.Thinking != "" {
			thinkChunks++
		}
		if c.Message.Content != "" {
			if answerChunks == 0 {
				r.toAnswer = time.Since(start)
			}
			answerChunks++
			answer.WriteString(c.Message.Content)
		}
		if c.Done {
			final = c
		}
		return nil
	})
	r.total = time.Since(start)
	if err != nil {
		r.err = err
		return r
	}

	r.thinkTokens, r.answerTokens = thinkChunks, answerChunks
	if n := final.EvalCount; n > 0 && thinkChunks+answerChunks > 0 {
		r.thinkTokens = int(math.Round(float64(n) * float64(thinkChunks) / float64(thinkChunks+answerChunks)))
		r.answerTokens = n - r.thinkTokens
	}
	if final.EvalDuration > 0 {
		r.tgRate = float64(final.EvalCount) / final.EvalDuration.Seconds()
	}
	r.truncated = final.DoneReason == "length"
	if n, ok := lastNumber(answer.String()); ok {
		r.got = strconv.Itoa(n)
		r.correct = n == thinkTasks[task].answer
	}
	return r
}

// summary returns the counts and means of one level.
func (r thinkRun) summary() (correct, truncated int, think, answer, toAnswer, total, tg float64) {
	var n, nAnswered int
	for _, t := range r.tasks {
		if t.err != nil {
			continue
		}
		n++
		if t.correct {
			correct++
		}
		if t.truncated {
			truncated++
		}
		think += float64(t.thinkTokens)
		answer += float64(t.answerTokens)
		total += t.total.Seconds()
		tg += t.tgRate
		if t.toAnswer > 0 {
			nAnswered++
			toAnswer += t.toAnswer.Seconds()
		}
	}
	if n > 0 {
		think, answer, total, tg = think/float64(n), answer/float64(n), total/float64(n), tg/float64(n)
	}
	if nAnswered > 0 {
		toAnswer /= float64(nAnswered)
	}
	return
}

var modeLabels = map[string]string{modeHere: "this machine", modeSplit: "two machines", modeWorker: "worker first", modeTensor: "tensor parallel"}

// printThink prints the thinking tasks of one model.
func printThink(w io.Writer, runs []thinkRun) {
	if len(runs) == 0 {
		return
	}
	fmt.Fprintf(w, "\nthinking: %d tasks with known answers, temperature 0, warm on %s; means per task\n", len(thinkTasks), modeLabels[runs[0].mode])
	fmt.Fprintf(w, "%-12s %8s %10s %10s %10s %10s %8s\n", "level", "correct", "think tok", "answer tok", "to answer", "total", "tg t/s")
	var notes []string
	for _, r := range runs {
		if len(r.skipped) > 0 {
			notes = append(notes, "the model does not offer the level(s) "+strings.Join(r.skipped, ", "))
		}
		if r.err != nil && len(r.tasks) == 0 {
			fmt.Fprintf(w, "%-12s %s\n", r.level, firstLine(r.err.Error()))
			continue
		}
		correct, truncated, think, answer, toAnswer, total, tg := r.summary()
		fmt.Fprintf(w, "%-12s %8s %10.0f %10.0f %10s %10s %8.2f\n", r.level, fmt.Sprintf("%d/%d", correct, len(r.tasks)), think, answer,
			fmt.Sprintf("%.1f s", toAnswer), fmt.Sprintf("%.1f s", total), tg)
		if truncated > 0 {
			notes = append(notes, fmt.Sprintf("%s: %d task(s) hit --think-max-tokens", r.level, truncated))
		}
		var wrong []string
		for _, t := range r.tasks {
			if t.err == nil && !t.correct {
				got := t.got
				if got == "" {
					got = "no number"
				}
				wrong = append(wrong, fmt.Sprintf("task %d: %s, want %d", t.task+1, got, thinkTasks[t.task].answer))
			}
		}
		if len(wrong) > 0 {
			notes = append(notes, fmt.Sprintf("%s wrong: %s", r.level, strings.Join(wrong, "; ")))
		}
		if r.err != nil {
			notes = append(notes, fmt.Sprintf("%s: %s", r.level, firstLine(r.err.Error())))
		}
	}
	for _, n := range notes {
		fmt.Fprintf(w, "note: %s\n", n)
	}
}

// printBenchSummary prints one line per model: warm generation per placement
// and, with --think, correct answers and mean thinking tokens per level.
func printBenchSummary(w io.Writer, tgTokens int, results []modelBench) {
	withThink := slices.ContainsFunc(results, func(r modelBench) bool { return len(r.think) > 0 })
	fmt.Fprintf(w, "Summary: tg%d t/s warm\n", tgTokens)
	fmt.Fprintf(w, "%-34s %9s %8s %8s %8s %8s", "model", "size", "here", "split", "worker", "tensor")
	if withThink {
		fmt.Fprint(w, "  thinking: correct, think tokens")
	}
	fmt.Fprintln(w)
	for _, r := range results {
		fmt.Fprintf(w, "%-34s %9s", r.model, humanBytes(r.size))
		if r.err != nil {
			fmt.Fprintf(w, "  %s\n", firstLine(r.err.Error()))
			continue
		}
		for _, mode := range benchOrder {
			cell := "-"
			for _, run := range r.runs {
				if run.mode == mode && !run.cold && run.err == nil && len(run.tg) > 0 {
					mean, _ := meanStd(run.tg)
					cell = fmt.Sprintf("%.1f", mean)
				}
			}
			fmt.Fprintf(w, " %8s", cell)
		}
		if withThink {
			var parts []string
			for _, t := range r.think {
				if len(t.tasks) == 0 {
					parts = append(parts, t.level+" -")
					continue
				}
				correct, _, think, _, _, _, _ := t.summary()
				parts = append(parts, fmt.Sprintf("%s %d/%d %.0f", t.level, correct, len(t.tasks), think))
			}
			fmt.Fprintf(w, "  %s", strings.Join(parts, " · "))
		}
		fmt.Fprintln(w)
	}
}

type thinkRunResult struct {
	Level        string            `json:"level"`
	Mode         string            `json:"mode"`
	Error        string            `json:"error,omitempty"`
	Skipped      []string          `json:"skipped_levels,omitempty"`
	Correct      int               `json:"correct"`
	Tasks        int               `json:"tasks"`
	Truncated    int               `json:"truncated,omitempty"`
	ThinkTokens  float64           `json:"think_tokens"`  // mean per task
	AnswerTokens float64           `json:"answer_tokens"` // mean per task
	ToAnswerSec  float64           `json:"to_answer_seconds"`
	TotalSec     float64           `json:"total_seconds"`
	GenTPS       float64           `json:"gen_tok_s"`
	Details      []thinkTaskResult `json:"details"`
}

type thinkTaskResult struct {
	Task         int     `json:"task"`
	Want         int     `json:"want"`
	Got          string  `json:"got,omitempty"`
	Correct      bool    `json:"correct"`
	Truncated    bool    `json:"truncated,omitempty"`
	ThinkTokens  int     `json:"think_tokens"`
	AnswerTokens int     `json:"answer_tokens"`
	ToAnswerSec  float64 `json:"to_answer_seconds,omitempty"`
	TotalSec     float64 `json:"total_seconds"`
	GenTPS       float64 `json:"gen_tok_s,omitempty"`
	Error        string  `json:"error,omitempty"`
}

func (r thinkRun) export() thinkRunResult {
	out := thinkRunResult{Level: r.level, Mode: r.mode, Skipped: r.skipped, Tasks: len(r.tasks), Details: []thinkTaskResult{}}
	out.Correct, out.Truncated, out.ThinkTokens, out.AnswerTokens, out.ToAnswerSec, out.TotalSec, out.GenTPS = r.summary()
	if r.err != nil {
		out.Error = firstLine(r.err.Error())
	}
	for _, t := range r.tasks {
		d := thinkTaskResult{Task: t.task + 1, Want: thinkTasks[t.task].answer, Got: t.got, Correct: t.correct, Truncated: t.truncated,
			ThinkTokens: t.thinkTokens, AnswerTokens: t.answerTokens, ToAnswerSec: t.toAnswer.Seconds(), TotalSec: t.total.Seconds(), GenTPS: t.tgRate}
		if t.err != nil {
			d.Error = firstLine(t.err.Error())
		}
		out.Details = append(out.Details, d)
	}
	return out
}
