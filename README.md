# 🚀 TensorRT Inference Optimization Guide

> A comprehensive guide for optimizing and deploying deep learning models using NVIDIA TensorRT — covering model conversion, engine building, quantization, and best practices.

---

## 📋 Table of Contents

- [What is TensorRT?](#what-is-tensorrt)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Core Workflow](#core-workflow)
- [Model Conversion](#model-conversion)
  - [ONNX → TensorRT](#onnx--tensorrt)
  - [PyTorch → TensorRT (Torch-TensorRT)](#pytorch--tensorrt-torch-tensorrt)
- [Building a TensorRT Engine](#building-a-tensorrt-engine)
- [Precision Modes](#precision-modes)
- [Running Inference](#running-inference)
- [Benchmarking with trtexec](#benchmarking-with-trtexec)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)
- [References](#references)

---

## What is TensorRT?

NVIDIA TensorRT is an SDK for **high-performance deep learning inference** on NVIDIA GPUs. It takes trained models from frameworks like PyTorch, TensorFlow, and ONNX, and compiles them into optimized runtime engines.

**Key benefits:**
- ⚡ Dramatically reduced inference latency
- 🧠 Mixed precision support: FP32, FP16, BF16, FP8, INT8, FP4 (Blackwell only)
- 📦 Layer fusion, kernel auto-tuning, and memory optimization
- 🔄 Dynamic shape support for variable input sizes
- 🤖 Specialized optimizations for Transformers and LLMs

---

## Prerequisites

| Requirement        | Minimum Version |
|--------------------|-----------------|
| NVIDIA GPU         | Compute Capability ≥ 7.0 (Turing+) |
| CUDA               | 11.8+ |
| cuDNN              | 8.6+ |
| TensorRT           | 8.6+ (10.x recommended) |
| Python             | 3.8+ |
| PyTorch (optional) | 2.0+ |

---

## Installation

### Option 1 —  uv (Python)
```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create and activate a virtual environment
uv venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Install TensorRT dependencies
uv pip install nvidia-pyindex
uv pip install tensorrt
uv pip install nvidia-tensorrt
```

### Option 2 — Docker (Recommended for better isolation)
```bash
docker pull nvcr.io/nvidia/tensorrt:24.xx-py3
docker run --gpus all -it --rm nvcr.io/nvidia/tensorrt:24.xx-py3
```

### Option 3 — NVIDIA TensorRT TAR Package
Follow the [official NVIDIA installation guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/quick-start-guide.html) for OS-level installation.

---

## Core Workflow

```
Trained Model (PyTorch / TF / ONNX)
│
▼
Export to ONNX
│
▼
TensorRT Parser / Builder
│
▼
Optimized .engine File
│
▼
Runtime Inference (C++ / Python)
```


---

## Model Conversion

### ONNX → TensorRT

**Step 1: Export your model to ONNX**
```python
import torch

model = MyModel().eval()
dummy_input = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=17,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
)
```

**Step 2: Convert ONNX to TensorRT Engine**
```python
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine(onnx_path: str, engine_path: str, fp16: bool = True):
    with trt.Builder(TRT_LOGGER) as builder, \
         builder.create_network(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH) as network, \
         trt.OnnxParser(network, TRT_LOGGER) as parser:

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    print(parser.get_error(error))
                raise RuntimeError("ONNX parsing failed")

        serialized_engine = builder.build_serialized_network(network, config)

        with open(engine_path, "wb") as f:
            f.write(serialized_engine)
        print(f"Engine saved to {engine_path}")

build_engine("model.onnx", "model.engine", fp16=True)
```

---

### PyTorch → TensorRT (Torch-TensorRT)

```python
import torch
import torch_tensorrt

model = MyModel().eval().cuda()
example_input = torch.randn(1, 3, 224, 224).cuda()

trt_model = torch_tensorrt.compile(
    model,
    inputs=[torch_tensorrt.Input(example_input.shape)],
    enabled_precisions={torch.float16}
)

output = trt_model(example_input)
```

---

## Building a TensorRT Engine

```python
import tensorrt as trt
import numpy as np

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def load_engine(engine_path: str):
    runtime = trt.Runtime(TRT_LOGGER)
    with open(engine_path, "rb") as f:
        return runtime.deserialize_cuda_engine(f.read())

engine = load_engine("model.engine")
print(f"Engine loaded. Num bindings: {engine.num_io_tensors}")
```

---

## Precision Modes

## Precision Modes

| Mode       | Speed             | Accuracy       | Use Case                              |
|------------|-------------------|----------------|---------------------------------------|
| FP32       | Baseline          | Full           | Debugging, baseline benchmarks        |
| FP16       | ~2× faster        | Minimal loss   | Most production deployments           |
| BF16       | ~2× faster        | Minimal loss   | Ampere+ GPUs, LLMs                    |
| INT8       | ~4× faster        | Slight loss    | Edge / latency-critical apps          |
| FP8        | ~8× faster        | Task-dependent | Hopper GPUs, LLMs                     |
| **FP4** 🆕 | **~16× faster**   | **Task-dependent** | **Blackwell GPUs only (SM 100+), image gen, LLMs** |

    ⚠️ FP4 requires ONNX opset 23 (onnx >= 1.18.0) and TensorRT 10.8+. It also uses a double quantization scheme with blockwise BF16 scaling factors for numerical stability, since FP4's dynamic range is extremely limited.

**Enabling INT8 calibration:**
```python
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = MyInt8Calibrator(calibration_data)
```

---

## Running Inference

```python
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np

def infer(engine, input_data: np.ndarray) -> np.ndarray:
    context = engine.create_execution_context()
    
    # Allocate device memory
    d_input = cuda.mem_alloc(input_data.nbytes)
    output = np.empty(, dtype=np.float32)[1]
    d_output = cuda.mem_alloc(output.nbytes)
    
    # Transfer input to GPU
    cuda.memcpy_htod(d_input, input_data)
    
    # Execute inference
    context.execute_v2(bindings=[int(d_input), int(d_output)])
    
    # Transfer output to CPU
    cuda.memcpy_dtoh(output, d_output)
    return output
```

---

## Benchmarking with trtexec

`trtexec` is TensorRT's built-in CLI benchmarking and engine-building tool.

**Build and benchmark an ONNX model:**
```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --fp16 \
        --shapes=input:4x3x224x224
```

**Profile a built engine:**
```bash
trtexec --loadEngine=model.engine \
        --shapes=input:4x3x224x224 \
        --noDataTransfers \
        --useCudaGraph \
        --useSpinWait \
        --profilingVerbosity=detailed \
        --dumpLayerInfo \
        --dumpProfile \
        --separateProfileRun
```

---

## Best Practices

- ✅ **Use FP16 by default** — minimal accuracy loss with ~2x speedup on most modern GPUs
- ✅ **Enable CUDA Graphs** (`--useCudaGraph`) to reduce kernel launch overhead
- ✅ **Profile with `trtexec`** before building your inference pipeline
- ✅ **Use dynamic shapes** for variable batch sizes with `optimization profiles`
- ✅ **Calibrate INT8 properly** — use at least 500+ representative samples
- ✅ **Serialize and cache your engine** — avoid rebuilding on every deployment
- ✅ **Pin memory** for host-device transfers to maximize throughput
- ✅ **Use streams** for concurrent multi-model inference

---

## Troubleshooting

| Issue | Likely Cause | Fix |
|-------|-------------|-----|
| `UNSUPPORTED_NODE` during ONNX parsing | Unsupported op or opset | Upgrade opset or write a custom plugin |
| Engine build OOM | Workspace too small | Increase `set_memory_pool_limit` |
| Accuracy degradation in FP16 | Overflow/underflow in layers | Use FP32 for sensitive layers via layer precision API |
| Slow first inference | Engine warm-up / CUDA JIT | Run 5–10 warm-up iterations before benchmarking |
| Dynamic shape mismatch | Profile not set | Add `add_optimization_profile()` in builder config |

---

## ⚙️ Build Time vs. Runtime Optimization

TensorRT follows a **compile-once, run-many** model — all heavy optimizations happen at **engine build time**, not during inference. This is the key architectural characteristic that makes TensorRT so fast in production.

### Two Distinct Phases

| Phase | When it runs | Duration (ResNet-50 example) |
|-------|-------------|-------------------------------|
| Engine build | Once, at deployment prep | Seconds to minutes |
| Warm-up inference | First 5–10 calls | ~2–3× slower than steady state |
| Steady-state inference | Every call after | e.g., ~1.23 ms |

> 💡 Warm-up cost exists because CUDA kernels are JIT-loaded on first execution — after that, latency fully stabilizes.

### What Gets Optimized at Build Time

The `.engine` file is compiled and tuned for a **specific GPU architecture** (e.g., Ampere A100, Hopper H100, Blackwell RTX 5090). Optimizations locked in at build time include:

- **Kernel auto-tuning** — selects the fastest CUDA kernels for your GPU's exact compute capabilities and input shapes
- **Layer fusion** — merges compatible ops into a single CUDA kernel, tailored to the hardware's memory hierarchy
- **Memory planning** — tensor lifetimes optimized for that GPU's VRAM layout
- **Precision selection** — FP16 / INT8 / FP4 paths compiled only if the hardware supports them

### ⚠️ Engines Are NOT Portable Across GPUs

An `.engine` file built on an **A100 will NOT run correctly on an H100 or RTX 4090**. Always rebuild on the target deployment hardware.

```bash
# Tag your engine with GPU info to avoid confusion
trtexec --onnx=model.onnx \
        --saveEngine=model_a100_fp16.engine \
        --fp16
```

For CI/CD pipelines, store engines with hardware metadata in the filename or artifact registry (e.g., `model_sm90_fp16.engine` for Hopper).

---

## References

- [NVIDIA TensorRT Official Docs](https://docs.nvidia.com/deeplearning/tensorrt/latest/)
- [TensorRT GitHub Repository](https://github.com/NVIDIA/TensorRT)
- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html)
- [Torch-TensorRT Documentation](https://docs.pytorch.org/TensorRT/)
- [TensorRT-LLM Quick Start](https://nvidia.github.io/TensorRT-LLM/quick-start-guide.html)

---

> 💡 **Tip for Data Science / Agentic Engineers:** TensorRT engines are platform-specific. Always build and cache your `.engine` files on the target deployment hardware, not your development machine.