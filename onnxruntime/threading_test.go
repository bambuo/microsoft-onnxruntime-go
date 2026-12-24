package onnxruntime

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"sync"
	"testing"
)

// globalPoolEnv 标记 TestGlobalThreadPools 创建的子进程。变量设置后 TestMain 跳过
// 初始化，由 TestGlobalThreadPoolsChild 以全局线程池模式执行冷启动。
const globalPoolEnv = "ORT_TEST_GLOBAL_POOL"

// TestInitWithGlobalThreadPoolsAfterInit 验证环境已初始化时调用
// InitWithGlobalThreadPools 不改变现有环境（进程级单例，幂等返回）。
func TestInitWithGlobalThreadPoolsAfterInit(t *testing.T) {
	if !IsInitialized() {
		t.Skip("ORT not initialized; set ORT_LIB_PATH")
	}
	if err := InitWithGlobalThreadPools(nil); err != nil {
		t.Fatalf("InitWithGlobalThreadPools after Init should be a no-op: %v", err)
	}
	if !IsInitialized() {
		t.Fatal("environment must stay initialized")
	}
}

// TestGlobalThreadPools 在子进程中以全局线程池模式完成冷启动：
// 创建环境、多会话共用线程池、并发推理、干净关闭。
func TestGlobalThreadPools(t *testing.T) {
	if os.Getenv("ORT_LIB_PATH") == "" {
		t.Skip("set ORT_LIB_PATH to run the global thread pool test")
	}

	cmd := exec.Command(os.Args[0], "-test.run=^TestGlobalThreadPoolsChild$", "-test.v")
	cmd.Env = append(os.Environ(), initRaceEnv+"=1", globalPoolEnv+"=1")
	out, err := cmd.CombinedOutput()
	if bytes.Contains(out, []byte("DATA RACE")) {
		t.Fatalf("data race in global thread pool subprocess:\n%s", out)
	}
	if err != nil {
		t.Fatalf("global thread pool subprocess failed: %v\n%s", err, out)
	}
}

// TestGlobalThreadPoolsChild 仅在 TestGlobalThreadPools 创建的子进程中运行。
func TestGlobalThreadPoolsChild(t *testing.T) {
	if os.Getenv(globalPoolEnv) != "1" {
		t.Skipf("only runs as the %s=1 subprocess of TestGlobalThreadPools", globalPoolEnv)
	}
	if IsInitialized() {
		t.Fatal("subprocess must start uninitialized")
	}

	cfg := &GlobalThreadPoolConfig{
		IntraOpNumThreads: 2,
		InterOpNumThreads: 1,
	}
	if err := InitWithGlobalThreadPools(cfg); err != nil {
		t.Fatalf("InitWithGlobalThreadPools: %v", err)
	}

	opts, err := NewSessionOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer opts.Close()
	if err := opts.DisablePerSessionThreads(); err != nil {
		t.Fatal(err)
	}

	// 多个会话共用全局线程池，模拟 det/rec/cls 多模型部署。
	const sessionCount = 3
	sessions := make([]*Session, sessionCount)
	for i := range sessions {
		sess, err := NewSession(testdataPath("add_f32.onnx"), opts)
		if err != nil {
			t.Fatalf("create session %d with global thread pools: %v", i, err)
		}
		sessions[i] = sess
	}

	// 并发推理验证共享线程池可用。
	var wg sync.WaitGroup
	errs := make(chan error, sessionCount*5)
	for i := range sessions {
		wg.Add(1)
		go func(sess *Session) {
			defer wg.Done()
			for range 5 {
				a, err := CreateTensor([]int64{2, 3}, []float32{1, 2, 3, 4, 5, 6})
				if err != nil {
					errs <- err
					return
				}
				b, err := CreateTensor([]int64{2, 3}, []float32{10, 20, 30, 40, 50, 60})
				if err != nil {
					_ = a.Close()
					errs <- err
					return
				}
				results, err := sess.Run(context.Background(),
					map[string]*Tensor{"A": a, "B": b}, []string{"C"})
				_ = a.Close()
				_ = b.Close()
				if err != nil {
					errs <- err
					continue
				}
				out, ok := results["C"]
				if !ok {
					errs <- fmt.Errorf("output C not found in results")
					continue
				}
				data, err := TensorData[float32](out)
				if err == nil && len(data) != 6 {
					err = fmt.Errorf("output C has %d elements, want 6", len(data))
				}
				if err != nil {
					errs <- err
				}
				_ = out.Close()
			}
		}(sessions[i])
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}

	for i, sess := range sessions {
		if err := sess.Close(); err != nil {
			t.Errorf("close session %d: %v", i, err)
		}
	}
	if err := Shutdown(); err != nil {
		t.Fatalf("shutdown with global thread pools: %v", err)
	}
}
