package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/cluster"
)

func TestRequestDetailsCarryNoContent(t *testing.T) {
	gin.SetMode(gin.TestMode)
	prev := cluster.Recorder
	cluster.Recorder = cluster.NewActivity()
	defer func() { cluster.Recorder = prev }()

	r := gin.New()
	r.Use(clusterActivityMiddleware())
	r.POST("/api/chat", func(c *gin.Context) {
		var req api.ChatRequest
		if err := c.ShouldBindJSON(&req); err != nil {
			t.Error(err)
		}
		describeChat(c, &req)
		c.String(http.StatusOK, `{"message":{"tool_calls":[{"function":{}}]},"done":false}`+"\n"+`{"done":true,"done_reason":"stop"}`)
	})
	body := `{"model":"m","think":"high","format":{"type":"object","title":"SECRET"},"tools":[{"type":"function","function":{"name":"SECRET"}}],
		"options":{"seed":7,"temperature":0.25,"num_ctx":1000000,"stop":["SECRET"],"SECRET":1},
		"messages":[{"role":"system","content":"SECRET"},{"role":"user","content":"SECRET","images":["AAAA"]}]}`
	req := httptest.NewRequest(http.MethodPost, "/api/chat", strings.NewReader(body))
	req.Header.Set("User-Agent", "test-app/1.0")
	r.ServeHTTP(httptest.NewRecorder(), req)

	got := cluster.Recorder.Snapshot().Recent[0]
	want := cluster.RequestDetails{
		UserAgent: "test-app/1.0", BodyBytes: int64(len(body)), Known: true, Stream: true, Think: "high",
		Messages: 2, Tools: 1, Images: 1, Format: "schema", Options: "temperature 0.25, seed 7, num_ctx 1000000",
	}
	if got.Details == nil || *got.Details != want {
		t.Fatalf("details %+v, want %+v", got.Details, want)
	}
	if got.Reason != cluster.ReasonToolCalls {
		t.Fatalf("reason %q", got.Reason)
	}
	if b, _ := json.Marshal(got); strings.Contains(string(b), "SECRET") {
		t.Fatalf("content in the record: %s", b)
	}
}

func TestResponseReason(t *testing.T) {
	for body, want := range map[string]string{
		`{"done":true,"done_reason":"length"}`:                                     "length",
		`data: {"choices":[{"finish_reason":"stop"}]}`:                             "stop",
		`data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"}}`:      "length",
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}`:        "stop",
		`data: {"type":"content_block_start","content_block":{"type":"tool_use"}}`: "tool_calls",
		`{"response":"say \"tool_calls\":[{","done":true,"done_reason":"stop"}`:  "stop",
		`{"models":[]}`: "",
	} {
		c, _ := gin.CreateTestContext(httptest.NewRecorder())
		w := &tailWriter{ResponseWriter: c.Writer}
		_, _ = w.WriteString(body)
		if got := w.reason(false); got != want {
			t.Errorf("%s: reason %q, want %q", body, got, want)
		}
	}
	w := &tailWriter{}
	if got := w.reason(true); got != "canceled" {
		t.Errorf("client gone: %q", got)
	}
}
