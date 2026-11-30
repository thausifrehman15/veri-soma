# Qwen3 四类实时识别

默认使用 Qwen3-VL-2B-Instruct Q8_0、对应 FP16 视觉编码器和 `door_label_four` 紧凑数组输出，最多返回 4 个实例。识别类别为 door / table / chair / person，同类允许多个实例，门另外带有 open / closed 状态。

```bash
cd /home/unitree/VLM_Go2
bash live_vlm/run_qwen3_candidate.sh
```

先停止其他相机程序。相机锁会拒绝第二个读取进程；Ctrl+C 会结束本次启动的预览、推理和模型服务。后台进程可用 `bash tools/stop_live_vlm.sh` 停止，只匹配本项目的 Python 入口。

将机器人端口 `18765` 转发到电脑。可用 `VLM_PREVIEW_PORT`、`VLM_CAMERA_INTERFACE` 覆盖端口和网卡，默认网卡为 `enP8p1s0`。左侧独立预览，右侧仅在对应分析原图上画框；图像年龄不是相机曝光时间。超过 15 秒隐藏过期框。预览帧率不等于识别帧率，推理只取最新帧，不积压视频。

当前配置：512 图像 token 上限、160 输出 token 上限、6 CPU 线程、CUDA 语言模型和视觉卸载、Flash Attention。采用图片在前的严格 JSON 紧凑数组，例如 `[["chair",100,200,500,800]]`，保留 0..1000 坐标校验。解析后仍输出原有名称、同类颜色、框和视觉方向接口。默认启用逐框流式输出，没有额外检测模型、跟踪或二次门复核。

### 门的开闭状态与场景外观

当前模型输出统一为五项数组：`["open door",x1,y1,x2,y2]` 或 `["closed door",x1,y1,x2,y2]`，
人、桌子和椅子仍用 person / table / chair。解析后两种门都恢复为 door 类，并附带 `door_state`。
只使用 open / closed，不输出 unknown。缺少状态的裸 door 或非法状态标签均拒绝，不默认补成 closed。
界面显示 `Door Open` / `Door Closed`：开门绿色 `#22c55e`，关门红色 `#ef4444`，
其他类别保留原颜色。旧六项 `door_state_four` 格式保留作历史对照，不再是默认。
状态由同一次 VLM 请求给出，流式显示会等该门行的坐标和状态都完整后再显示，不增加第二次识别。

当前场景约束：门板基本纯色、表面简单，复杂多色图案、密集线条、设备或杂物不作为门板。
门框、把手、铰链是允许的结构，开门后透出的室内背景与门板分开判断。
这是提示词中的场景先验，不是可靠的像素判据；纯色墙面仍需门框、门板或门洞等证据。
门外观规则仅用于门板，不能用来排除人、桌子或椅子，也不能将这些对象改标为门。

2026-11-30 四类回归对照复现：旧六项格式在人/椅子、多椅子图片中返回空数组。
统一格式后恢复这些图片中的人、椅子和桌子，并保留开门/关门；开门现场保存图可同时返回四类。
39 项测试通过，仍有柜体误报门和重复椅子框。详见 [四类修复与颜色](../results/fourclass_fix/20261130/REPORT.md)。

2026-11-30：37 项协议/流式/静止测试通过。真实 GPU 检查中，一张关门原图返回 closed，
当前开门视角返回 open，约 1.5 秒/次；另一个开门视角曾误报 closed，开门框范围也仍偏小。
没有对开闭准确率作保证，记录见 [门状态验证](../results/door_state/20261130/REPORT.md)。
切回不带状态的旧格式：`VLM_OUTPUT_PROFILE=array_four bash live_vlm/run_qwen3_candidate.sh`。

### 逐框显示

模型生成完一个完整且有效的物体后，立即更新本次分析原图上的框，后续框依次追加。
`Receiving boxes` 表示整条回复尚未结束，框仍是临时预测；新输入首框到达时同时切换分析图与框，流中断、
截断、无效坐标或最终 JSON 不合格时撤下本轮临时框。不会把半个框补齐，也不叠到另一帧画面上。
同一图像追加框时复用已解码图片，异步图片加载按输入序号和 SHA256 对齐。

2026-11-30 GPU 保存图测试：多椅子原本等待 2.83 秒完整返回，现在约 1.34 秒收到首框、
2.83 秒收到完整结果；人员图首框约 1.37 秒，完整约 2.39 秒。三张图、两轮、共 12 条完整回复，
两种方式最终原始文本完全一致。此处首框是客户端收齐并校验物体的时间，实际浏览器显示还含传输、
轮询和绘制延迟；单物体场景收益很小，总推理时间及 token 数基本不变。
详见 [逐框 GPU 验证](../results/streaming/20261130/REPORT.md)。

启动仍为 `bash live_vlm/run_qwen3_candidate.sh`。如需等整条回复后一次显示：

```bash
VLM_STREAM_RESULTS=0 bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh
```

`model/events.jsonl` 包含 `recognition_start`、`box_update` 和 `recognition_complete`；
统计完整识别请筛选 `is_final=true`，避免把追加框计为多帧。
`first_box_s` 是首个完整框的接收时间，`inference_s` 在最终记录中是完整请求耗时。
网页约 150 ms 检查新结果，文件桥接约 50 ms 检查一次；摄像头独立预览继续运行。

### 静止暂停与门框显示

默认比较当前相机画面与上一轮成功分析的画面：基本不变时暂停模型，不定时重复识别，
保留原分析图及其结果。机器人转向、有人进入等可见变化会恢复识别；这是画面变化判断，
不是里程计对机器人静止的判定。新一轮等待首框时保留上一张分析图，避免门框先消失再重画。
真实空结果或失败仍撤下框，不会把门类别强行保留到新图。

页面显示 `Analysis — paused (scene unchanged)` 和 `Held result; no new inference`。
`Input age` 仍是原分析图片年龄；`Scene checked` 是最近画面比较的年龄，二者不混用。
原图可超过 15 秒，但必须有两秒内的新画面比较支持保留；相机停帧或检查停止后撤下旧框。
现场连续 12 秒没有新识别，门框保持，相机仍约 5 FPS；未宣称修复模型本身的全部漏检。
详见 [静止与门框验证](../results/static_gate/20261130/REPORT.md)。

需要持续重复识别时：

```bash
VLM_STATIC_GATE=0 bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_candidate.sh
```

`static_pause` / `static_resume` 事件记录跳过与恢复；缓存保留更新不计为新的模型识别。

### 门框不相连、不重叠

按本场景约束，显示层仅保留互不相连、互不重叠的门框。后返回的门框若与已经保留的门框
相交或边/角接触，就隐藏后者；任意正间隙都允许，不另设最小距离。保留模型先完整返回的框，
不伪造置信度、不合并或拆分坐标。此规则仅用于 door，人、桌子、椅子之间及它们与门的重叠不受影响。

开门仍绿色，关门仍红色；同一区域开闭判断冲突时保留先返回的状态并记录冲突。
`raw_reply` 和推理事件保留完整原输出，网页显示隐藏数量，API 的 `door_layout.suppressed`
记录原索引、保留索引和原因。`raw_detection_count` 与显示框数量可以不同。
这次不改提示词、模型或额外调用 GPU；47 项测试在 PC 和机器人通过。

这只是图像框的显示约束：模型若只给出一个过大的框，不能据此自动恢复两扇门；先返回的框也未必正确。
细节见 [门框布局规则](../results/door_layout/20261130/REPORT.md)。

2026-11-30：此前因另一套 Ollama 占用内存暂停；之后 GPU 余量恢复，按用户要求重新启动。
语言 29/29 层和视觉编码器均在 CUDA 上，恢复首轮完整识别 3.39 秒、首框 1.80 秒。
清理了历次实时会话的 13 个临时帧快照（约 2.3 MiB），录制、标注及报告保留。

### 可见 Path、方向与同帧问答

`run_qwen3_compact.sh` 默认使用 `scene_path`：沿用自然类别数组、Q8 语言 + FP16 视觉，
最多 4 个门/桌/椅/人实例和 1 个主要地面候选，总上限 5 行，生成上限仍为 160 token。
VLM 用 `["path",x1,y1,x2,y2]` 给出地面的大致范围；显示前，在同一张 JPEG 上以
最长边 320 像素的低分辨率做两轮 CPU GrabCut，结合已检测物体范围排除大障碍。
只保留最大连通区域，面积小于整图 4% 的区域省略，忽略小碎片和细缝，保留较大内部空洞。
浅青色半透明阴影直接填充提取出的不规则轮廓（最多 64 个顶点），大障碍空洞不填色；不画外框。
提取失败时只隐藏 Path，其他类别保留，不退回填满矩形；原始 VLM 输出和图像保持不变。
没有新增识别模型或 GPU 调用；只缓存最近一次轮廓计算，不排队处理历史帧。
API 保留 `polygon_1000`、`polygon_normalized`、`polygon_area_fraction`、`polygon_center_uv`；
`bbox_*` 只是多边形的包围范围，含 `box_is_polygon_envelope=true`，不能当作区域掩码。
显示来源明确标注为 `vlm_roi_cpu_grabcut`，包含 `floor_refinement.processing_ms`。
这是基于 VLM 范围与图像外观的近似区域，仍可能偏离真实地面，不是通行保证，不产生运动指令。
曾测试 `scene_polygon` 直接生成顶点，但 2B 出现重复点、矩形和人物范围误作 Path，未设为默认。

框的第二行显示 `Front-left / Front / Front-right` 与 `upper / middle / lower image`，
按物体框中心或 Path 多边形重心所在画面的三等分计算，不额外生成方向 token。前方假设来自前视相机，外参尚未标定；
图像上下不表示远近或前后，后方不可观测。API 保留 `robot_frame_valid=false`、
`navigation_valid=false`，真实距离/深度仍为空。Path 额外含
`passability_verified=false`、`route_available=false`。

页面下方的聊天区支持 `Where are the chairs?`、`Where is the path?` 或中文类别问题。
它查询当前**已显示分析帧**的 VLM 结果，在浏览器内生成位置说明，不再次调用 GPU；
不是开放式通用问答。回答附原帧图片、帧号、完整 SHA256、提问时输入年龄，
后续检测换帧不会改变这条回答。尚未完整返回的检测标为 provisional；
过期/无效/尚未加载的结果拒绝回答。没有返回某类仅表示未检出，不表示真实不存在。
画面静止时可查询保留的原分析帧，同时明确标注静止保留；画面持续变化时仍只取最新帧，无输入队列。

保留四类模式回退：停止本项目后运行
`VLM_OUTPUT_PROFILE=door_label_four bash live_vlm/run_qwen3_compact.sh`。
仅看视频：`go2_fast_preview.py --monitor-only`（需指定 runtime 内的 `--output`）。

2026-11-30：六张保存图片、每种格式各测三次。最终数组提示词下，多椅子 4.42→2.84 秒、人员 3.46→2.38 秒、单门 2.01→1.38 秒；对应输出 token 为 114→74、86→59、30→19。仍有重复框、桌椅混淆及框范围变化，不能声明准确率无损。此为保存图测试，未进行新的现场连续识别验收。完整记录见 `results/compact_array/20261130_final/REPORT.md`。

显式启动紧凑数组：`bash live_vlm/run_qwen3_compact.sh`。切回原对象 JSON：

```bash
VLM_OUTPUT_PROFILE=light_four bash live_vlm/run_qwen3_candidate.sh
```

Q4 GPU 独立测试入口（语言 Q4_K_M，视觉仍为同一个 FP16 mmproj）：

```bash
bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_q4.sh
```

2026-11-30 同图 Q8/Q4 各 24 次：生成吞吐中位数约 37.1→44.2 token/s。
多椅子完整请求 2.89→2.59 秒，但人员场景 2.43→2.68 秒，Q4 多报了柜体上的门；
另一张图椅子重复框从 2 个增至 4 个。Q4 作为独立试验保留，默认仍为 Q8。
两者均验证语言 29/29 层和视觉在 CUDA 上；没有改功耗、时钟或系统配置。
详见 [Q4/Q8 对照与选择](../results/quantization_comparison/20261130/REVIEW.md)。
也可用 `VLM_QUANTIZATION=Q4_K_M` 或 `Q8_0` 覆盖量化；启动前会检查模型和视觉文件是否存在。

数字类别数组试验入口：

```bash
bash /home/unitree/VLM_Go2/live_vlm/run_qwen3_ids.sh
```

协议名为 `id_array_four`，固定 `0=door`、`1=table`、`2=chair`、`3=person`。
单个椅子示例：`[[2,100,200,500,800]]`；空结果仍为 `[]`，坐标仍为 0..1000，最多 4 个实例。
类别 ID 必须是整数 0..3，布尔、浮点数、字符串和未知 ID 均拒绝；无效几何和被截断的结果仍拒绝。
解析后恢复原英文名称，因此界面的同类颜色、框和视觉方向接口不变。
该入口默认仍为 Q8_0 + FP16 视觉，使用现有 CUDA 引擎，不额外引入检测器或补框。
原英文数组入口 `run_qwen3_candidate.sh`、Q4 入口 `run_qwen3_q4.sh` 保持原有输出格式。

此项尚不作为默认：首轮 GPU 对比中，单门从 19 token/1.40 秒变为 19 token/1.52 秒，
且误报成人；多椅子出现重复错框。当前更明确的编号提示词尚未完成视觉测试，第二轮因另一套
Ollama 占用 GPU 内存而未加载成功。未停止其他项目，也未回退 CPU。
详见 [数字类别试验与限制](../results/compact_array/20261130_numeric_ids/REVIEW.md)。

切回原 4B Q4：停止现有程序后运行：

```bash
VLM_MODEL_SIZE=4b bash live_vlm/run_qwen3_fast.sh
```

运行日志在 `runtime/live/qwen3_<UTC>_*/`，含 `preview.log`、`model/events.jsonl`、`model/command.json` 和后端日志。新版 CUDA 程序位于 `runtime/llama_cpp_48ac7369/bin/`，以 `$ORIGIN` 加载同目录动态库，编译目录已清理。新机器运行 `bash scripts/build_qwen3_runtime.sh` 构建。原引擎入口为 `bash live_vlm/run_qwen3_fast.sh`，使用 `runtime/llama_cpp/bin/`。原 Qwen2 兼容配置仍在 `runtime/go2_vlm_server.json`。

新版同图椅子场景 4.44 秒（原引擎 5.16 秒），人员场景 3.53 秒（原引擎 4.05 秒），真门样本 1.99 秒（原引擎 2.19 秒）。现场多目标识别约 4–5 秒/轮，仍有漏检和重复框。详见 [引擎对照报告](../results/engine_comparison/20261125/REPORT.md) 和 [原轻量模型报告](../results/model_comparison/qwen3_2b/REPORT.md)。这些结果不能用于距离、通行性或运动决策。
