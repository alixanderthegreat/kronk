package devices

import "testing"

// TestList_fallbackWithoutLlama: with llama.cpp not loaded, List reports no
// devices unless a Fallback is registered; with one, it reports the fallback's
// GPUs (and only GPUs) beside the CPU, counts them, and Backend names them.
func TestList_fallbackWithoutLlama(t *testing.T) {
	if Ready() {
		t.Skip("llama.cpp is loaded in this process")
	}
	t.Cleanup(func() { fallback.Store(nil) })

	fallback.Store(nil)
	if got := List(); got.GPUCount != 0 || len(got.Devices) != 0 || Backend() != "" {
		t.Fatalf("no fallback: %d GPUs, %d devices, backend %q", got.GPUCount, len(got.Devices), Backend())
	}

	var asked []bool
	RegisterFallback(func(includeMemory bool) []DeviceInfo {
		asked = append(asked, includeMemory)
		return []DeviceInfo{
			{Index: 0, Name: "CUDA0", Type: "gpu_cuda", Backend: "CUDA", TotalBytes: 16 << 30, FreeBytes: 15 << 30},
			{Index: 1, Name: "CUDA1", Type: "gpu_cuda", Backend: "CUDA", TotalBytes: 16 << 30, FreeBytes: 14 << 30},
			{Index: 2, Name: "odd", Type: "unknown"},
		}
	})
	got := List()
	if got.GPUCount != 2 || got.GPUTotalBytes != 32<<30 || !got.SupportsGPUOffload {
		t.Errorf("GPUs %d, total %d, offload %v (want 2, 32 GiB, true)", got.GPUCount, got.GPUTotalBytes, got.SupportsGPUOffload)
	}
	if len(got.Devices) != 3 || got.Devices[0].Type != "cpu" || got.Devices[1].Name != "CUDA0" || got.Devices[2].Name != "CUDA1" {
		t.Errorf("devices %+v (want CPU, CUDA0, CUDA1)", got.Devices)
	}
	if got.Devices[1].FreeBytes != 15<<30 || got.SystemRAMBytes == 0 {
		t.Errorf("memory: CUDA0 free %d, system RAM %d", got.Devices[1].FreeBytes, got.SystemRAMBytes)
	}
	if n := List(WithIncludeCPU(false)); len(n.Devices) != 2 {
		t.Errorf("without the CPU: %d devices, want 2", len(n.Devices))
	}
	asked = nil
	if b := Backend(); b != "cuda" || len(asked) != 1 || asked[0] {
		t.Errorf("Backend %q, memory asked %v (want cuda, asked once without memory)", b, asked)
	}
}
