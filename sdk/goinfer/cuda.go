//go:build cuda

package goinfer

// Built with -tags cuda, the backend can run on goinfer's native CUDA backend
// (GOINFER_BACKEND=cuda or auto). It needs only the NVIDIA driver: goinfer
// loads libcuda.so.1 at run time and its kernels are embedded as PTX, so the
// binary stays cgo-free and no CUDA toolkit is needed.
import _ "github.com/townsendmerino/goinfer/backend/cuda"
