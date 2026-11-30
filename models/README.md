# Qwen3-VL Model Assets

Model weights are excluded from Git. Download the pinned GGUF language weights and matching FP16 `mmproj` vision encoders listed in [`assets.json`](assets.json), and verify their SHA256 checksums before deployment on Unitree Go2 (Jetson Orin NX 16GB):

- **Default Live Model (`Qwen3-VL-2B Q8_0 + FP16 mmproj`)**: [`Qwen/Qwen3-VL-2B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) (`52d6c8ffea26cc873ac5ad116f8631268d7eb503`) — `Qwen3VL-2B-Instruct-Q8_0.gguf` + `mmproj-Qwen3VL-2B-Instruct-F16.gguf`.
- **Optional Fast Q4 Trial (`Qwen3-VL-2B Q4_K_M + FP16 mmproj`)**: `Qwen3VL-2B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-2B-Instruct-F16.gguf`.
- **Optional 4B Comparison (`Qwen3-VL-4B Q4_K_M + FP16 mmproj`)**: [`Qwen/Qwen3-VL-4B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) (`1cd86afb9a95c410a6038ab3b40d8b578c892266`).

Never mix `mmproj` vision encoders across different model sizes or families.
