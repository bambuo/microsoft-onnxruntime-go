# AGENTS.md

本文件面向在本仓库工作的 AI 编码代理,说明项目结构与工作约定。

## 项目定位

ONNX Runtime C API 的 Go 绑定(`github.com/bambuo/microsoft-onnxruntime-go`),
单 module、单 package `onnxruntime`。通过 `purego` 加载原生共享库,**不使用 cgo**,
平台加载逻辑在 `load_unix.go` / `load_windows.go`,`purego.go` 持有全部 C API 符号绑定。

## 构建与测试

- Go 1.27,依赖仅 `github.com/ebitengine/purego` 与 `golang.org/x/sys`。
- 原生测试需要 ONNX Runtime 共享库,两种方式任选其一:
  - 设置 `ORT_LIB_PATH` 指向库所在目录;
  - 或将库放到 `.ort-lib/lib`(已 gitignore,不入库)。
- 两者都没有时,`TestMain`(见 `onnxruntime/ort_test.go`)会跳过初始化,
  仅运行 ABI 契约等纯 Go 测试(`ort_api_contract_test.go`)。
- 运行:`go test ./onnxruntime/...`。

## 测试数据

`testdata/*.onnx` 由 `testdata/gen_models.py` 生成(需 Python 环境 + `onnx` 包)。
修改模型需求时改脚本重新生成,不要手工编辑 `.onnx` 二进制文件。

## Lint

- 使用 golangci-lint(v2),配置见 `.golangci.yml`。
- 启用:gocritic、govet、errcheck、staticcheck、unused、ineffassign、gosec。
- 已知豁免(改动时保持一致,不要绕开规则本身):
  - gosec `G103`(原生指针传递)对整个库豁免——绑定库的指针操作是有意为之;
  - `errcheck` 与 `gosec` 在 `_test.go` 中豁免;
  - gocritic 关闭 `ifElseChain`、`dupSubExpr`。

## 代码约定

- 注释与文档使用中文(参考 `doc.go` 的 package 注释风格),标识符与错误消息遵循 Go 惯例。
- 错误必须处理或向上传递,禁止忽略返回的 `error`。
- 涉及原生内存的生命周期:Session、Tensor、SessionOptions、IoBinding 等句柄须显式关闭
  (`Close`/`Destroy`);除 `Session.Run` 明确支持并发外,其余句柄默认串行使用。
- 新增 C API 绑定时,在 `purego.go` 中声明符号,并同步核对
  `onnxruntime_c_api.h` 的签名;新增行为须有对应测试。
