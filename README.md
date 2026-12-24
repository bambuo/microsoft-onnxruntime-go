# microsoft-onnxruntime-go

[ONNX Runtime](https://onnxruntime.ai/) C API 的 Go 绑定。

纯 Go 实现:通过 [purego](https://github.com/ebitengine/purego) 直接加载共享库,
**不依赖 cgo**,无需 C 工具链即可交叉编译;张量接口基于泛型,类型安全且无反射开销。

## 特性

- **无 cgo** —— 运行时动态加载 `libonnxruntime`,保留纯 Go 的构建与交叉编译体验
- **泛型张量** —— `CreateTensor[T]` / `TensorData[T]` 直接操作原生 Go 切片
- **context 取消** —— `Session.Run` 接受 `context.Context`,超时或取消即终止推理
- **并发安全** —— 同一 `Session` 支持多 goroutine 并发 `Run`
- **完整覆盖常用 API** —— I/O Binding、Map/Sequence/String 张量、模型元数据、
  执行模式与线程数配置、性能剖析、遥测开关
- **日志接入 Go** —— `SessionOptions.SetUserLogger` 将 ORT 日志桥接到 Go 回调
- **全局线程池** —— 多模型部署时可共享一套线程池,降低线程开销

## 要求

- Go 1.27+
- ONNX Runtime 共享库(从 [onnxruntime releases](https://github.com/microsoft/onnxruntime/releases)
  下载,或由部署环境提供)

## 安装

```bash
go get github.com/bambuo/microsoft-onnxruntime-go
```

## 快速开始

```go
package main

import (
	"context"
	"fmt"

	"github.com/bambuo/microsoft-onnxruntime-go/onnxruntime"
)

func main() {
	// 须在 Init 前调用;目录或库文件路径均可。
	// 不调用时也可用环境变量 ORT_LIB_PATH,或依赖系统库搜索路径。
	onnxruntime.SetSharedLibraryPath("/opt/onnxruntime/lib")

	if err := onnxruntime.Init(); err != nil {
		panic(err)
	}
	defer onnxruntime.Shutdown()

	// opts 传 nil 使用默认配置,详见 SessionOptions。
	session, err := onnxruntime.NewSession("model.onnx", nil)
	if err != nil {
		panic(err)
	}
	defer session.Close()

	// 查看模型的输入输出(动态维度以 -1 表示)。
	for _, in := range session.Inputs() {
		fmt.Println("input:", in.Name, in.Shape)
	}

	input, err := onnxruntime.CreateTensor(
		[]int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	if err != nil {
		panic(err)
	}
	defer input.Close()

	// 支持通过 context 取消推理。
	outputs, err := session.Run(context.Background(),
		map[string]*onnxruntime.Tensor{"input": input},
		[]string{"output"})
	if err != nil {
		panic(err)
	}

	result, err := onnxruntime.TensorData[float32](outputs["output"])
	if err != nil {
		panic(err)
	}
	fmt.Println(result)

	// Session 与 Tensor 均须显式关闭,上面已用 defer 处理。
	for _, t := range outputs {
		t.Close()
	}
}
```

`CreateTensor` 的元素类型支持 `bool`、`int8/16/32/64`、`uint8/16/32/64`、`float32/64`;
字符串张量用 `CreateStringTensor`,Float16/BFloat16 用 `NewTensorFromBytes`。

## 生命周期与并发

- 顺序:`SetSharedLibraryPath` → `Init` → 创建/使用 `Session`、`Tensor` 等 → `Shutdown`
- `Session`、`Tensor`、`SessionOptions`、`RunOptions`、`IOBinding` 等句柄**必须显式关闭**,
  重复 `Close` 安全,`Close` 后使用返回错误
- 同一 `Session` 可多 goroutine 并发 `Run`;其余句柄(张量、选项等)须串行使用
- `Shutdown` 释放进程级环境;`Init` 幂等,失败后可重试

## 高级用法

```go
opts, _ := onnxruntime.NewSessionOptions()
defer opts.Close()

// 全局线程池模式:Init 前调用 InitWithGlobalThreadPools,
// 并对每个会话 DisablePerSessionThreads,所有会话共用线程池。
// onnxruntime.InitWithGlobalThreadPools(nil)
// opts.DisablePerSessionThreads()

// 将 ONNX Runtime 日志桥接到 Go 侧(回调可能并发进入,须并发安全)。
opts.SetUserLogger(onnxruntime.LoggerFunc(
	func(sev onnxruntime.LogLevel, category, logID, codeLoc, msg string) {
		log.Printf("[ort] %v %s: %s", sev, category, msg)
	}))

session, _ := onnxruntime.NewSession("model.onnx", opts)
```

常用 API 速览:

| 用途 | API |
| --- | --- |
| 单次/批量推理 | `Session.Run` / `Session.RunWithOptions` |
| 推理级选项(日志、tag、终止) | `NewRunOptions` + `SetLogSeverityLevel` 等 |
| 零拷贝预绑定输入输出 | `NewIOBinding` + `BindInput` / `BindOutput` |
| 查看模型签名 | `Session.Inputs` / `Session.Outputs` / `ModelMetadata` |
| 序列/映射张量 | `NewSequence` / `NewMap` / `NewMapFromGoMap` |
| 执行提供者 | `AvailableProviders` |
| 版本信息 | `GetVersion` / `APIVersion` |
| 错误信息 | `*OrtError{Code ErrorCode, Msg string}` |

## 运行测试

原生库测试需要 ONNX Runtime 共享库,两种方式任选:

```bash
# 方式一:环境变量指向库目录
ORT_LIB_PATH=/path/to/onnxruntime/lib go test ./onnxruntime/...

# 方式二:放到默认位置(已 gitignore)
mkdir -p .ort-lib/lib && cp /path/to/libonnxruntime.* .ort-lib/lib/
go test ./onnxruntime/...
```

两者都缺失时自动跳过需要原生库的测试,仅运行纯 Go 的 ABI 契约测试。

## 开发

- Lint 使用 golangci-lint(v2),配置见 `.golangci.yml`
- `testdata/*.onnx` 由 `testdata/gen_models.py` 生成(Python + `onnx` 包)
- 仓库工作约定(构建、测试、代码风格)见 [AGENTS.md](AGENTS.md)

## 许可证

[MIT](LICENSE) © Microsoft Corporation
