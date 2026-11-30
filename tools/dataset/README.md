# Go2 连续数据采集

2026-11-26：工具部署在 `/home/unitree/VLM_Go2/tools/dataset/`。只订阅现有 ROS 2 数据，不启动导航、不发送运动或重定位命令，不修改 `/home/unitree/go2_slam_vlm`。当前没有独立 ground truth；输出位姿明确标为 `slam_reference`。

## 2026-11-28 更新

`run04_20min` 已完成：正常录制 1200 秒，9 个 SQLite 文件均通过完整性检查，实际消息数与元数据一致。录制期间仅检查进程、日志和文件大小，禁止打开正在写入的数据库；写入使用 WAL、NORMAL 同步及 5 秒锁等待。包含读锁冲突复现的 9 项测试通过。

机器人在录制结束后重启，首次导出被打断；已保留旧结果并在 `derived_retry01/` 重新完成导出。最终视频 1920×1080、1198.626 秒、9015 帧全部可解码；视频帧索引、297643 条 IMU 索引和 870554 行消息时间索引通过核对。SLAM 参考位姿 23630 个有效、23 个缺失，因此传感器与视频通过，参考轨迹仍非完整、非独立真值。最终依据为会话目录中的 `final_report.json`，而非 `verification.json` 的整体 `complete` 标志。

已在 VLM 的 `runtime/dataset_sensor_source/` 建立独立传感器副本；`tools/dataset/sensor_stack.py` 启动相机、里程计、TF 和独立 slam_toolbox，不启用运动控制、站点采集或自动定位。原项目文件不参与写入。当前副本和参数已准备好时，可用 `/usr/bin/python3 -B tools/dataset/sensor_stack.py` 启动；已有传感器或定位进程时会拒绝重复启动。

录制默认使用 `/go2/camera/image_raw/full/compressed`：直接保存 SDK 原始 JPEG，不缩放、不再次编码。10 秒实录已验证 1920×1080 连续 MP4 可解码 48 帧，帧数与 bag 一致，IMU 2334 条、原始点云 133 条，保留全部消息时间索引。实际相机输出约 5–6 FPS。原 raw 大图通道在本次短录中为零帧，因此不作为默认录像通道；它仍可显式选择。

该短录开头约 0.4 秒的 SLAM 参考 TF 不足，177 个有效参考位姿、7 个缺失，严格完整性检查未全通过。传感器采集完整与参考轨迹完整分开报告，缺失不补造；没有独立 ground truth。持续录制停止后仍需检查最终报告。

## 2026-11-26 录包保护修复

`run02` 曾因监看进度函数复用路径变量，导致状态 JSON 覆盖 rosbag 数据库和元数据；这段录制不可用，保留原目录用于核查。修复已将状态路径与 bag 文件路径分离，禁止应用 JSON 写入 bag 子目录，并增加 SQLite 文件头与 rosbag 元数据校验。

已通过 7 项合成回归测试，包含 rosbag 写入期间的状态更新及视频时间戳验证。修复后的真实长录仍需验证；正式采集前先录短样本，确认视频、IMU 和点云均可读，不以页面显示 Recording 或退出码 0 当作数据完整的证明。

```bash
bash tools/dataset/run_dataset.sh record --name validation --duration 10
```

## 开始与停止

确保传感器桥接和定位正在运行；录制命令本身不会启动它们。可使用上面的 VLM 独立副本，避免启动其他项目的导航和站点采集。

```bash
cd /home/unitree/VLM_Go2

# 仅检查发布者、消息类型和 QoS，不录制数据
bash tools/dataset/run_dataset.sh inspect

# 连续采集 60 秒，随后自动导出视频和参考轨迹
bash tools/dataset/run_dataset.sh record --name corridor --duration 60
```

持续采集直到手动停止：

```bash
bash tools/dataset/run_dataset.sh record --name corridor --duration 0
```

按一次 **Ctrl+C** 停止本次录包，等待它关闭 rosbag、导出 MP4 和索引。导出时再按 Ctrl+C 可中断导出，原始 bag 保留。不会停止另一个项目的节点。终端会打印 `SESSION=...`，请记下该目录。

除合成回归检查外，已完成上面记录的真实短样本验证。非零消息数不代表零丢帧，长录结束后仍需复核。

## 采集时查看画面

`record` 默认启动或复用监看页面：**http://127.0.0.1:18766/**。在 VS Code 的 Ports 面板转发机器人端口 `18766`，然后打开本地地址。本次电脑端已单独建立了该端口转发。

页面显示实时相机、相机源时间戳、IMU/点云消息频率、录制时长、bag 文件大小和磁盘余量，并区分 `Recording`、导出中、完成和只监看。页面使用压缩相机话题，预览最多约 5 FPS；这不改变录包所选相机分辨率。页面上的消息计数是监看节点收到的数量，不等于 rosbag 已落盘数量，最终以录后校验为准。超过两秒无新相机帧会标为 STALE。

默认开启监看时，工具会等待新鲜预览帧后再启动录包；20 秒仍无画面会拒绝开始，页面保留供检查。预览正常仍不等于录包零丢帧，最终视频帧数以录后验证为准。

先看画面而不录制：

```bash
bash tools/dataset/run_dataset.sh monitor
```

已经有监看进程时直接打开网页即可，无需重复启动。按 Ctrl+C 结束录制后，监看可继续显示导出与完成状态。只关闭监看、不影响录包：

```bash
bash tools/dataset/run_dataset.sh stop-monitor
```

纯后台采集可加 `--no-monitor`。端口冲突时可用 `record --monitor-port 18767`；需相应转发该端口。

## 保存内容

```text
/home/unitree/VLM_Go2/datasets/<UTC时间>_corridor/
  manifest.json                  时间锚点、数据来源、非独立真值声明
  preflight.json                 话题、类型和发布者
  qos.yaml                       按现有发布者生成的订阅 QoS
  command.json / recorder.log    本次录制参数与日志
  source_snapshot/               只读复制的地图、站点、URDF、参数和消息定义
  bag/
    metadata.yaml                ROS 2 bag 元数据
    *.db3                        连续消息，单文件约 1 GiB 时切分
  derived/
    camera.mp4                   连续视频，保留实际帧间时间间隔
    timestamps.csv               视频每帧与 ROS/录包时间的对应关系
    message_timestamps.csv       IMU、点云、位姿、TF 等所有消息的时间索引
    lidar_imu.csv                LiDAR IMU 数值及原始时间戳
    slam_reference.tum           map→base_link 参考轨迹，绝非独立 GT
    slam_reference.csv           参考轨迹、录包时间与缺失状态
    export.json                  视频帧数、轨迹覆盖及时间修正情况
  verification.json              录包消息数、视频实际帧数和参考轨迹覆盖检查
```

相机在 bag 中保存为连续消息流，录制结束后导出一个 MP4，**不生成逐帧 JPG/PNG**。视频编码放在录制后执行，以减少实时采集负担。MP4 为观看与标注使用的有损派生视频；默认 bag 保留原相机像素，精确图像分析应使用 bag。

主要话题：

| 数据 | 话题 | 说明 |
|---|---|---|
| LiDAR IMU | `/utlidar/imu` | 标准 `sensor_msgs/Imu`，包含在 rosbag 中 |
| 机身状态及 IMU | `/lf/lowstate`、`/lf/sportmodestate` | 原始 Unitree 消息，保留设备 tick，不猜测其时钟换算 |
| 原始点云 | `/utlidar/cloud` | 完整 PointCloud2，不丢弃强度、时间等原有字段 |
| 去畸变点云 | `/utlidar/cloud_deskewed` | 与原始点云分开保存 |
| 处理后点云 | `/go2/lidar/points`、`/scan` | 便于与原始数据对照 |
| 相机 | `/go2/camera/image_raw/full/compressed` | 默认保存原分辨率的 SDK JPEG 和时间戳 |
| 位姿与坐标变换 | `/utlidar/robot_odom`、`/go2/odom`、`/tf`、`/tf_static`、`/amcl_pose` | 保留不同来源；导出参考轨迹不静默替换为 odom |
| 地图与标志物 | `/map`、`/go2/aruco_detections` | 辅助参考，不当作外部真值 |

缺少必需发布者会拒绝开始。可选话题仅在检查时存在发布者才加入；正式采集前可再运行 inspect。工具没有启用 `/cmd_vel`、`/goal_pose`、`/initialpose` 等控制话题的记录或发布。

## 时间戳：录制时保存，导出时建立索引

- rosbag 每条消息保存录包系统接收时间，同时原样保留消息内部的 `header.stamp`。
- `message_timestamps.csv` 分列记录 `bag_receive_ns`、`source_header_stamp_ns`、坐标系和话题内序号。TF 每个变换可有一行；没有 Header 的消息留空，不伪造源时间。
- `timestamps.csv` 的 `frame_index` 对应 MP4 解码帧顺序，并保存相机 Header 时间、录包接收时间和 `video_pts_ns`。MP4 用录包接收时间建立相对播放时间，不强行拉成固定帧率。
- `manifest.json` 保存开始和停止的主机 Unix/monotonic 纳秒时间锚点。不同设备的 Header 时钟尚未验证同源，不宣称硬件同步。
- 当前相机桥接在发布时才写 ROS 时间，SDK 工作进程没有传出曝光时间。因此相机 Header 是**程序发布时间**，不是曝光时刻；需要后续标定相机时延。
- 若录包时间倒退，MP4 会为可播放性微调 PTS，并在 CSV/导出报告中保留原始时间与修正记录。

## Ground truth 审核结论

没有外部测量参考时，不能把本系统用于闭环定位的 SLAM/AMCL/LIO 结果再当作独立轨迹真值。站点坐标也由机器人位姿和 ArUco 估计生成，不能单独作为独立 GT。

检查到的限制：

1. `backend/aruco_navigation.py:63–79` 使用默认/近似相机内参、零畸变；其他分辨率的焦距使用 `0.65×图像宽度` 近似。
2. `ros2_rviz/go2_rviz_bridge.py:993–1041` 通过当前估计位姿计算和平均站点坐标。
3. 相机消息标为 `front_camera`；URDF 的该帧使用机器人轴约定，没有独立 optical 帧。做相机—LiDAR 投影前要核对光学坐标旋转及外参。
4. 地图、标志物检测、IMU 和点云可作为离线研究数据；如需轨迹 ATE/RPE 的严格真值，应另行接入动捕、全站仪或独立测量且完成标定的标志物系统。

导出轨迹只使用录入的 TF 在 `/go2/odom` 的 Header 时间查询 `map→base_link`。缺失变换会逐条标记，不用最新 TF、零值或其他坐标系偷偷补齐。传感器完整和参考轨迹完整分别报告，不能由文件存在推断数据有效。

## 容量、导出与复核

默认保存完整分辨率的 SDK JPEG；实际占用还包含点云和其他消息。工具默认保留 10 GiB 空闲空间，到达余量时停止录包。显式选择 raw BGR 时数据量会显著增加，且应先验证确有图像落盘。

若接受现有桥接的约 640 像素宽压缩画面，可降低占用：

```bash
bash tools/dataset/run_dataset.sh record --name compressed --duration 60 \
  --camera-topic /go2/camera/image_raw/compressed
```

该选项不是完整分辨率。实际画面频率由现有相机源决定，不保证 30 FPS。录制增加订阅和磁盘负载，应先检查一个短样本。

需要先只录包，稍后导出视频：

```bash
bash tools/dataset/run_dataset.sh record --name corridor --duration 60 --no-export
bash tools/dataset/run_dataset.sh export /home/unitree/VLM_Go2/datasets/<SESSION>
bash tools/dataset/run_dataset.sh verify /home/unitree/VLM_Go2/datasets/<SESSION>
```

导出中断后默认不覆盖已有输出，可以使用新的派生目录：

```bash
bash tools/dataset/run_dataset.sh export /home/unitree/VLM_Go2/datasets/<SESSION> --output-name derived_retry
bash tools/dataset/run_dataset.sh verify /home/unitree/VLM_Go2/datasets/<SESSION> --derived-name derived_retry
```

`verify` 检查必需话题非空、MP4 实际帧数是否与相机消息数一致、参考轨迹是否完整。它不能证明 DDS 零丢包、严格硬同步或位姿是真值。若参考轨迹缺失，会报告不完整并保留已经录到的数据。不要在运行中的机器人 ROS 域直接回放 bag；离线回放使用独立 ROS_DOMAIN_ID。

实现依据：[ROS 2 Humble rosbag2](https://github.com/ros2/rosbag2/tree/humble)、[PyAV 时间戳接口](https://pyav.org/docs/stable/api/packet.html)。本工具使用机器人现有依赖，没有修改原项目或安装系统软件。
