# 独立比较 llama.cpp

2026-11-25：候选固定为上游提交 `48ac7369600b7b760c91bd87d1527cadda9df517`。

机器人路径：

- 原版：`/home/unitree/VLM_Go2/runtime/llama_cpp/bin/llama-server`
- 新版：`/home/unitree/VLM_Go2/runtime/llama_cpp_48ac7369/bin/llama-server`，附构建来源与动态库指纹。
- 完整私有对照：`runtime/llama_compare/20261125_48ac7369/report/`，保留最终报告、逐次输出及六张对照图。
- 仓库报告：[最终引擎对照](../results/engine_comparison/20261125/REPORT.md)，仅包含公共输入的结果图。
- 整理后删除了源码、编译目录、缓存及重复中间输出。新版运行包通过同目录 `$ORIGIN` 加载，重建入口为 `bash scripts/build_qwen3_runtime.sh`。

原版二进制自报 `commit unknown`，以记录的 SHA256 标识；配置文件中的 source_commit 仅作为声明保留，不能当作已验证的二进制来源。

使用相同 Qwen3-VL-2B Q8_0、FP16 mmproj、六张保存图片、light_four 请求。四个测试块按旧—新—新—旧执行，单块每张图一次；每个版本每张图两次。每次启动先预热一次，不纳入请求耗时。

固定条件：6 线程、batch 2048、ubatch 512、4096 上下文、512 图像 token 上限、160 输出 token 上限、最多四个实例、FP16 K/V、Flash Attention、CUDA 语言及视觉卸载、seed 42、temperature 0、cache_prompt=false。图片不额外缩放，模型不重新量化。独立模型服务只监听本机随机端口。

候选使用现有 CUDA 工具链编译，`GGML_CUDA=ON`、`CMAKE_CUDA_ARCHITECTURES=87`、Release。没有改变 JetPack、驱动或功耗设置。

如果需要重跑，先确认没有其他推理服务，再指定一个尚不存在的输出目录：

```bash
cd /home/unitree/VLM_Go2
python3 -B tools/model_comparison/llama_engine_compare.py \
  --candidate runtime/llama_cpp_48ac7369/bin/llama-server \
  --output runtime/llama_compare/20261125_48ac7369/repeat_01
python3 -B tools/model_comparison/summarize_llama_compare.py \
  runtime/llama_compare/20261125_48ac7369/repeat_01 \
  --output runtime/llama_compare/20261125_48ac7369/report_repeat_01
```

脚本不会停止别人的推理服务；发现服务已运行会退出。比较结束后只停止自己启动的进程，不自动切换实时入口。输入图像与原配置做前后完整性检查。

优先比较同图总耗时、实际输出 token 数和 Decode token/s，再看框范围、门误报和漏检。输出变短或漏检导致的耗时下降不等于引擎加速。这里没有逐框人工真值，不能据此声称 mAP 提升。多任务共用机器人可能增加测量波动。

现场参考图及其对照图保留在不上传 Git 的 runtime 目录。此流程不读取摄像头、不发机器人运动指令。

## 本轮结果

已完成 24 次请求。真门 2.189s → 1.987s，椅子场景 5.160s → 4.435s，人员场景 4.050s → 3.533s（各两次的中位数）。对应输出 token 数完全相同，主要收益来自 Decode，整组累计请求耗时下降约 11.3%。

本组类别及目标数量一致，框有少量变化；桌子漏检和重复椅子框仍存在。结果支持将候选用于下一轮实时比较，尚未自动替换默认入口。详细结论保存在独立运行目录的 `report/REVIEW.md`。

## 查看新版实时效果

```bash
cd /home/unitree/VLM_Go2
bash live_vlm/run_qwen3_candidate.sh
```

专用入口选择独立候选引擎，仍使用 2B Q8_0、FP16 mmproj 和 light_four。网页显示 `candidate engine`，画面端口为 18765。普通 `run_qwen3_fast.sh` 在未设置 `VLM_LLAMA_BINARY` 时仍选择原引擎。

本次由电脑建立的转发地址是 `http://127.0.0.1:18765/`。左侧为实时预览，右侧为识别对应的原图与框。停止本项目识别可运行 `bash tools/stop_live_vlm.sh`。
