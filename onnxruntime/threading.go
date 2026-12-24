package onnxruntime

import (
	"fmt"
	"math"
	"unsafe"
)

// GlobalThreadPoolConfig 描述 InitWithGlobalThreadPools 创建的全局共享线程池。
// 各字段零值表示采用 ONNX Runtime 默认配置；配置仅在环境创建期间读取一次。
type GlobalThreadPoolConfig struct {
	// IntraOpNumThreads 是单个算子内部使用的线程数，0 表示默认。
	IntraOpNumThreads int
	// InterOpNumThreads 是并行执行独立算子使用的线程数，0 表示默认。
	InterOpNumThreads int
	// SpinAllowSpinning 报告空闲线程是否自旋等待。
	// 自旋可降低小模型推理延迟，但会增加空闲 CPU 占用；默认允许自旋。
	SpinAllowSpinning bool
	// IntraOpThreadAffinity 设置 intra-op 线程的 CPU 亲和性，如 "1-8;8-16"。
	// 空字符串表示不设置。分号分隔各线程，逗号分隔处理器编号，支持区间。
	// 配置项数须等于 intra-op 线程数减一：ORT 不为调用方主线程设置亲和性。
	IntraOpThreadAffinity string
}

// InitWithGlobalThreadPools 初始化带全局共享线程池的 ONNX Runtime 环境，并关闭平台遥测。
// 环境为进程级单例，须在 Init 之前调用；两者谁先成功执行，谁决定环境的线程池模式，
// 已初始化时调用不改变现有环境。cfg 为 nil 时使用默认线程池配置。
//
// 由该环境创建的会话须设置 SessionOptions.DisablePerSessionThreads 才会使用全局线程池。
// 多个会话共用线程池可显著减少 det/rec/cls 这类多模型部署的线程开销。
func InitWithGlobalThreadPools(cfg *GlobalThreadPoolConfig) error {
	return initializeEnv(func() (ortThreadingOptions, func(), error) {
		return createGlobalThreadPool(cfg)
	})
}

// createGlobalThreadPool 按配置创建线程池选项，返回创建的句柄和释放函数。
// ORT 只在环境创建期间读取配置，释放函数可在环境创建后立即执行。
// 出错时句柄已在函数内释放，返回的释放函数为 nil。
func createGlobalThreadPool(cfg *GlobalThreadPoolConfig) (ortThreadingOptions, func(), error) {
	var opts ortThreadingOptions
	if err := checkStatus(api.createThreadingOptions(unsafe.Pointer(&opts))); err != nil {
		return nil, nil, wrapErr("create threading options", err)
	}
	release := func() { api.releaseThreadingOptions(opts) }
	fail := func(err error) (ortThreadingOptions, func(), error) {
		release()
		return nil, nil, err
	}

	if cfg == nil {
		return opts, release, nil
	}

	if cfg.IntraOpNumThreads < 0 {
		return fail(fmt.Errorf("ort: global thread pools: intra op thread count must be non-negative, got %d", cfg.IntraOpNumThreads))
	}
	if cfg.IntraOpNumThreads > math.MaxInt32 {
		return fail(fmt.Errorf("ort: global thread pools: intra op thread count %d does not fit in C int", cfg.IntraOpNumThreads))
	}
	if cfg.IntraOpNumThreads != 0 {
		if err := checkStatus(api.setGlobalIntraOpNumThreads(opts, int32(cfg.IntraOpNumThreads))); err != nil {
			return fail(wrapErr("set global intra op threads", err))
		}
	}

	if cfg.InterOpNumThreads < 0 {
		return fail(fmt.Errorf("ort: global thread pools: inter op thread count must be non-negative, got %d", cfg.InterOpNumThreads))
	}
	if cfg.InterOpNumThreads > math.MaxInt32 {
		return fail(fmt.Errorf("ort: global thread pools: inter op thread count %d does not fit in C int", cfg.InterOpNumThreads))
	}
	if cfg.InterOpNumThreads != 0 {
		if err := checkStatus(api.setGlobalInterOpNumThreads(opts, int32(cfg.InterOpNumThreads))); err != nil {
			return fail(wrapErr("set global inter op threads", err))
		}
	}

	if err := checkStatus(api.setGlobalSpinControl(opts, boolToInt32(cfg.SpinAllowSpinning))); err != nil {
		return fail(wrapErr("set global spin control", err))
	}

	if cfg.IntraOpThreadAffinity != "" {
		if err := rejectNUL(cfg.IntraOpThreadAffinity, "thread affinity string"); err != nil {
			return fail(err)
		}
		cAffinity, freeAffinity := cString(cfg.IntraOpThreadAffinity)
		err := checkStatus(api.setGlobalIntraOpThreadAffinity(opts, cAffinity))
		freeAffinity()
		if err != nil {
			return fail(wrapErr("set global intra op thread affinity", err))
		}
	}

	return opts, release, nil
}

func boolToInt32(b bool) int32 {
	if b {
		return 1
	}
	return 0
}
