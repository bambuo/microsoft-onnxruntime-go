package onnxruntime

import (
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"
)

// logEntry 记录一次回调收到的日志事件。
type logEntry struct {
	severity     LogLevel
	category     string
	logID        string
	codeLocation string
	message      string
}

// logCollector 并发安全地收集日志回调。回调可能从 ORT 内部线程并发进入。
type logCollector struct {
	mu   sync.Mutex
	logs []logEntry
}

func (c *logCollector) logger() LoggerFunc {
	return func(severity LogLevel, category, logID, codeLocation, message string) {
		c.mu.Lock()
		c.logs = append(c.logs, logEntry{severity, category, logID, codeLocation, message})
		c.mu.Unlock()
	}
}

func (c *logCollector) entries() []logEntry {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]logEntry(nil), c.logs...)
}

// TestSetUserLoggerReceivesLogs 验证会话创建期间 ORT 通过 Go 回调发出日志，
// 且回调中的 logID 与 SetSessionLogID 设置的会话日志标识一致。
func TestSetUserLoggerReceivesLogs(t *testing.T) {
	if !IsInitialized() {
		t.Skip("ORT not initialized; set ORT_LIB_PATH")
	}

	collector := &logCollector{}
	opts, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer opts.Close()

	if err := opts.SetUserLogger(collector.logger()); err != nil {
		t.Fatal(err)
	}
	if err := opts.SetSessionLogID("go-binding-log-test"); err != nil {
		t.Fatal(err)
	}
	if err := opts.SetSessionLogSeverityLevel(int(LogLevelInfo)); err != nil {
		t.Fatal(err)
	}

	sess, err := NewSession(testdataPath("add_f32.onnx"), opts)
	if err != nil {
		t.Fatal(err)
	}
	defer sess.Close()

	// 日志在会话创建期间由 ORT 同步发出，会话返回后即可检查。
	entries := collector.entries()
	if len(entries) == 0 {
		t.Fatal("expected at least one log event during session creation")
	}

	found := false
	for _, e := range entries {
		if e.severity < LogLevelVerbose || e.severity > LogLevelFatal {
			t.Errorf("log severity %d outside LogLevel range", e.severity)
		}
		if e.logID != "go-binding-log-test" {
			t.Errorf("log ID = %q, want %q", e.logID, "go-binding-log-test")
		}
		if e.category == "" {
			t.Errorf("log category is empty: %+v", e)
		}
		if e.severity == LogLevelInfo && strings.Contains(e.message, "onnxruntime") {
			found = true
		}
	}
	// 记录实际收到的样例，便于观察 ORT 的日志形态。
	for i, e := range entries {
		if i >= 5 {
			break
		}
		t.Logf("entry[%d]: severity=%v category=%q logID=%q message=%q", i, e.severity, e.category, e.logID, e.message)
	}
	if !found {
		t.Errorf("no INFO log about the model was received; entries: %+v", entries)
	}
}

// TestSetUserLoggerNilRestoresDefault 验证 fn 为 nil 时恢复默认日志，会话仍可创建。
func TestSetUserLoggerNilRestoresDefault(t *testing.T) {
	if !IsInitialized() {
		t.Skip("ORT not initialized; set ORT_LIB_PATH")
	}

	collector := &logCollector{}
	opts, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer opts.Close()

	if err := opts.SetUserLogger(collector.logger()); err != nil {
		t.Fatal(err)
	}
	if err := opts.SetUserLogger(nil); err != nil {
		t.Fatalf("SetUserLogger(nil) should restore the default logger: %v", err)
	}

	sess, err := NewSession(testdataPath("add_f32.onnx"), opts)
	if err != nil {
		t.Fatalf("session creation with restored default logger: %v", err)
	}
	sess.Close()

	if got := len(collector.entries()); got != 0 {
		t.Errorf("restored default logger still delivered %d events", got)
	}
}

// TestSetUserLoggerConcurrentSessions 验证多个会话并发使用各自的回调。
func TestSetUserLoggerConcurrentSessions(t *testing.T) {
	if !IsInitialized() {
		t.Skip("ORT not initialized; set ORT_LIB_PATH")
	}

	const sessions = 4
	collectors := make([]*logCollector, sessions)
	for i := range collectors {
		collectors[i] = &logCollector{}
	}

	var wg sync.WaitGroup
	errs := make(chan error, sessions)
	for i := range sessions {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			opts, err := NewSessionOptions()
			if err != nil {
				errs <- err
				return
			}
			defer opts.Close()
			if err := opts.SetUserLogger(collectors[i].logger()); err != nil {
				errs <- err
				return
			}
			if err := opts.SetSessionLogID(fmt.Sprintf("concurrent-%d", i)); err != nil {
				errs <- err
				return
			}
			sess, err := NewSession(testdataPath("add_f32.onnx"), opts)
			if err != nil {
				errs <- err
				return
			}
			sess.Close()
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}

	// 每个会话的日志只应到达自己的回调，logID 可作判别依据。
	for i, c := range collectors {
		for _, e := range c.entries() {
			if want := fmt.Sprintf("concurrent-%d", i); e.logID != want {
				t.Errorf("collector %d received log meant for %q: %+v", i, e.logID, e)
			}
		}
	}
}

func TestSetUserLoggerClosedOptions(t *testing.T) {
	if !IsInitialized() {
		t.Skip("ORT not initialized; set ORT_LIB_PATH")
	}
	opts, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	if err := opts.Close(); err != nil {
		t.Fatal(err)
	}
	if err := opts.SetUserLogger(func(LogLevel, string, string, string, string) {}); err == nil {
		t.Fatal("expected error setting user logger on closed options")
	}
}

func TestSessionLogSetters(t *testing.T) {
	if !IsInitialized() {
		t.Skip("ORT not initialized; set ORT_LIB_PATH")
	}
	opts, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer opts.Close()

	if err := opts.SetSessionLogID("my-session"); err != nil {
		t.Fatal(err)
	}
	if err := opts.SetSessionLogSeverityLevel(int(LogLevelWarning)); err != nil {
		t.Fatal(err)
	}
	if err := opts.SetSessionLogVerbosityLevel(0); err != nil {
		t.Fatal(err)
	}

	if err := opts.SetSessionLogID("bad\x00id"); err == nil {
		t.Fatal("expected error for NUL in session log id")
	}
	if err := opts.SetSessionLogSeverityLevel(int(int64(math.MaxInt32) + 1)); err == nil {
		t.Fatal("expected error for severity outside C int range")
	}
	if err := opts.SetSessionLogVerbosityLevel(int(int64(math.MinInt32) - 1)); err == nil {
		t.Fatal("expected error for verbosity outside C int range")
	}
}

// TestSessionLogSettersAfterClose 验证关闭后的选项上报错。
func TestSessionLogSettersAfterClose(t *testing.T) {
	if !IsInitialized() {
		t.Skip("ORT not initialized; set ORT_LIB_PATH")
	}
	opts, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	opts.Close()

	tests := []struct {
		name string
		call func() error
	}{
		{"SetSessionLogID", func() error { return opts.SetSessionLogID("id") }},
		{"SetSessionLogSeverityLevel", func() error { return opts.SetSessionLogSeverityLevel(1) }},
		{"SetSessionLogVerbosityLevel", func() error { return opts.SetSessionLogVerbosityLevel(1) }},
		{"DisablePerSessionThreads", opts.DisablePerSessionThreads},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.call(); err == nil {
				t.Fatal("expected error after Close")
			}
		})
	}
}

// TestDisablePerSessionThreadsSetter 验证选项本身可设置；真实生效须配合
// InitWithGlobalThreadPools 创建的环境，由 TestGlobalThreadPools 端到端覆盖。
func TestDisablePerSessionThreadsSetter(t *testing.T) {
	if !IsInitialized() {
		t.Skip("ORT not initialized; set ORT_LIB_PATH")
	}
	opts, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer opts.Close()
	if err := opts.DisablePerSessionThreads(); err != nil {
		t.Fatalf("DisablePerSessionThreads: %v", err)
	}
}
