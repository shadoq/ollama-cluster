package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
)

// describeChat and describeGenerate record what a request asks for, for the
// details of the last requests on the /cluster page: counts and settings
// only, never content. OpenAI-compatible and Anthropic requests arrive here
// converted.
func describeChat(c *gin.Context, req *api.ChatRequest) {
	d := cluster.RequestDetails{
		Stream:   req.Stream == nil || *req.Stream,
		Think:    thinkText(req.Think),
		Messages: len(req.Messages),
		Tools:    len(req.Tools),
		Format:   formatText(req.Format),
		Options:  optionsText(req.Options),
	}
	for _, m := range req.Messages {
		d.Images += len(m.Images)
	}
	cluster.Recorder.Describe(cluster.RequestID(c.Request.Context()), d)
}

func describeGenerate(c *gin.Context, req *api.GenerateRequest) {
	cluster.Recorder.Describe(cluster.RequestID(c.Request.Context()), cluster.RequestDetails{
		Stream:  req.Stream == nil || *req.Stream,
		Think:   thinkText(req.Think),
		Images:  len(req.Images),
		Format:  formatText(req.Format),
		Options: optionsText(req.Options),
	})
}

func thinkText(t *api.ThinkValue) string {
	switch {
	case t == nil:
		return ""
	case t.IsString():
		if s := t.String(); len(s) <= 16 {
			return s
		}
		return "other"
	case t.Bool():
		return "on"
	}
	return "off"
}

func formatText(f json.RawMessage) string {
	switch f = bytes.TrimSpace(f); {
	case len(f) == 0, string(f) == "null", string(f) == `""`:
		return ""
	case f[0] == '{':
		return "schema"
	}
	return "json"
}

// shownOptions are the options the page shows; all of them are numbers.
var shownOptions = []string{
	"temperature", "top_p", "top_k", "min_p", "seed", "num_predict", "num_ctx", "num_keep",
	"repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty", "draft_num_predict", "num_batch", "num_gpu",
}

func optionsText(opts map[string]any) string {
	var out []string
	for _, k := range shownOptions {
		switch v := opts[k].(type) {
		case float64:
			out = append(out, k+" "+strconv.FormatFloat(v, 'f', -1, 64))
		case int:
			out = append(out, fmt.Sprintf("%s %d", k, v))
		}
	}
	return strings.Join(out, ", ")
}
