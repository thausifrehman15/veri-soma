# Runtime

此目录仅保留机器人运行文件和本机诊断，不作为 GitHub 源码提交。

- `llama_cpp/bin/`：固定版本 CUDA llama-server 及必要动态库；同目录 `$ORIGIN` 加载，不依赖已删除的旧构建目录。
- `llama_cpp_48ac7369/bin/`：已完成同图对照并接入实时画面的新版独立运行包；附 LICENSE、source_commit.txt 和 build_info.json。
- `llama_compare/20261125_48ac7369/report/`：含私有现场图的完整引擎对照；源码、编译文件、缓存和重复中间输出已清理。
- `llama_cpp/source_commit.txt`、`build_info.json`、`LICENSE`：构建来源与说明。
- `live/`：本项目新运行的预览、结果和模型日志。
- `reference_inputs/20261123/`：两张重要现场输入及校验清单，仅保留在机器人和桌面，不上传仓库。
- `maintenance/`：最近一次整理、验证与发布记录。
- `go2_vlm_server.json`：兼容 Qwen2 的基础配置；Qwen3 入口使用同一 CUDA 二进制并覆盖模型参数。

GitHub 不携带 ARM CUDA 二进制或模型权重；桌面保留已有本地权重，不额外复制机器人权重和 ARM 二进制。新版重建运行 `bash scripts/build_qwen3_runtime.sh`，原版重建运行 `bash scripts/build_go2_runtime.sh`；源码及构建中间文件生成在 `runtime/build/`。先停止本项目服务，再重建或替换后端。
