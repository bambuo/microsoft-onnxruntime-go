package onnxruntime

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// LogLevel 与 C API 的 OrtLoggingLevel 对应。
type LogLevel int

const (
	LogLevelVerbose LogLevel = 0
	LogLevelInfo    LogLevel = 1
	LogLevelWarning LogLevel = 2
	LogLevelError   LogLevel = 3
	LogLevelFatal   LogLevel = 4
)

func (l LogLevel) String() string {
	switch l {
	case LogLevelVerbose:
		return "Verbose"
	case LogLevelInfo:
		return "Info"
	case LogLevelWarning:
		return "Warning"
	case LogLevelError:
		return "Error"
	case LogLevelFatal:
		return "Fatal"
	default:
		return fmt.Sprintf("LogLevel(%d)", int(l))
	}
}

// LoggerFunc 接收 ONNX Runtime 的日志事件。
// category 如 "onnxruntime"；logID 为环境或会话的日志标识；
// codeLocation 为产生日志的 C++ 源位置，可能为空。
type LoggerFunc func(severity LogLevel, category, logID, codeLocation, message string)

// logTrampolineOnce 保证 C 回调跳板只注册一次。
var logTrampolineOnce sync.Once

// logTrampoline 是传给 ORT 的 C 函数指针，由 purego.NewCallback 生成。
var logTrampoline cLogFn

// loggerEntry 是一次 SetUserLogger 注册的回调条目。
// 条目一经注册即被钉住且不解除：ORT 的回调无法撤销，
// 原生侧存续期间随时可能携带其指针进入跳板。
type loggerEntry struct {
	fn  LoggerFunc
	pin runtime.Pinner
}

// logRegistry 保存已注册的日志条目。键为传给 ORT 的条目指针；
// 钉住保证指针不变，注册表保持条目不被回收。
var logRegistry struct {
	sync.RWMutex
	entries map[unsafe.Pointer]*loggerEntry
}

// logTrampolineFn 是 OrtLoggingFunction 的 Go 实现。
// 它可能从 ONNX Runtime 的内部线程并发调用，由 purego 调度到 Go 协程执行。
func logTrampolineFn(param unsafe.Pointer, severity int32, category, logID, codeLocation, message cCharPtr) {
	logRegistry.RLock()
	entry := logRegistry.entries[param]
	logRegistry.RUnlock()
	if entry == nil {
		return
	}
	entry.fn(LogLevel(severity), goString(category), goString(logID), goString(codeLocation), goString(message))
}

func registerLogTrampoline() {
	logTrampolineOnce.Do(func() {
		p := purego.NewCallback(logTrampolineFn)
		// 取址后再解引用，避免 unsafe.Pointer 的直接数值转换被 go vet 拦截。
		logTrampoline = *(*cLogFn)(unsafe.Pointer(&p))
		logRegistry.entries = make(map[unsafe.Pointer]*loggerEntry)
	})
}

func registerLogger(fn LoggerFunc) unsafe.Pointer {
	entry := &loggerEntry{fn: fn}
	// 钉住条目使地址恒定，原生侧可在任意时刻携带该指针回调。
	entry.pin.Pin(unsafe.Pointer(entry))
	logRegistry.Lock()
	defer logRegistry.Unlock()
	logRegistry.entries[unsafe.Pointer(entry)] = entry
	return unsafe.Pointer(entry)
}

// SetUserLogger 为由这些选项创建的会话设置自定义日志回调，替代默认日志输出。
// fn 为 nil 时恢复默认日志。回调可能从 ONNX Runtime 的内部线程并发调用，
// 由 purego 调度到 Go 协程执行，因此回调须并发安全且不得 panic。
//
// 通过选项创建的每个会话在存续期间都可能发出日志，注册的条目无法撤销，
// 请避免以高频变化的闭包反复调用，以免注册表持续增长。
func (o *SessionOptions) SetUserLogger(fn LoggerFunc) error {
	if err := o.lockUsable("set user logger"); err != nil {
		return err
	}
	defer o.unlock()

	var cFn cLogFn
	var param cVoidPtr
	if fn != nil {
		registerLogTrampoline()
		param = registerLogger(fn)
		cFn = logTrampoline
	}
	return wrapErr("set user logger", checkStatus(api.setUserLoggingFunction(o.handle, cFn, param)))
}
