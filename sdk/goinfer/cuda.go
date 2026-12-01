//go:build cuda

package goinfer

// Built with -tags cuda, the backend can run on goinfer's native CUDA backend
// (GOINFER_BACKEND=cuda or auto). It needs only the NVIDIA driver: goinfer
// loads libcuda.so.1 at run time and its kernels are embedded as PTX, so the
// binary stays cgo-free and no CUDA toolkit is needed.
import (
	"fmt"

	"github.com/ardanlabs/kronk/sdk/tools/devices"
	gc "github.com/eitamring/gocudrv/cuda"
	_ "github.com/townsendmerino/goinfer/backend/cuda"
)

// Such a kronk can run with no llama.cpp at all, and the pool's planner then
// learns the GPUs from the driver instead of from ggml.
func init() {
	devices.RegisterFallback(cudaDevices)
}

// cudaDevices lists the driver's CUDA devices as ggml names them (CUDA0,
// CUDA1, ...), with their total and free memory when asked: free memory needs
// a context, so each device's primary context, which goinfer shares, is held
// for the query. No driver or no device is no devices.
func cudaDevices(includeMemory bool) []devices.DeviceInfo {
	if gc.Init() != nil {
		return nil
	}
	n, err := gc.DeviceCount()
	if err != nil {
		return nil
	}
	out := make([]devices.DeviceInfo, 0, n)
	for i := range n {
		d, err := gc.GetDevice(i)
		if err != nil {
			continue
		}
		name, _ := d.Name()
		info := devices.DeviceInfo{Index: i, Name: fmt.Sprintf("CUDA%d", i), Description: name, Type: "gpu_cuda", HardwareType: "GPU", Backend: "CUDA"}
		if includeMemory {
			info.TotalBytes, _ = d.TotalMemory()
			info.FreeBytes = info.TotalBytes
			if cx, err := d.Primary(); err == nil {
				if free, total, err := cx.MemInfo(); err == nil {
					info.FreeBytes, info.TotalBytes = free, total
				}
				cx.Close()
			}
		}
		out = append(out, info)
	}
	return out
}
