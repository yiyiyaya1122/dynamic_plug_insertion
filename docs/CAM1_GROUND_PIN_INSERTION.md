# 单相机地线针动态插入

目标是先验证固定夹持、固定插座姿态、插座仅沿 Base Y 平移的闭环。任务独立于旧的跟随 UI，使用 PULSA 7 的 User 0 / Tool 0。启动本身不发送运动指令。当前默认相机命名空间是 `/cam_0`，可用 `--camera-namespace` 切换。

## 当前实现与验证边界

- RGB 自然特征 SIFT 匹配参考面板，RANSAC 单应性把参考孔口跟踪到当前图像。孔的三维位置由孔口像素与对齐深度拟合的插座平面求交得到。地线针相对 Tool 0 的位置由一帧 RGB-D 和 35 mm 针长测定，之后每帧用当前法兰位姿把该刚性偏移变到 Base。金属针尖深度不再参与闭环。
- 用 0.30 秒 Base 位置窗口最小二乘拟合 Y 速度。跟随采用速度前馈 + Y 位置比例反馈，始终保持初始末端姿态。
- 粗接近按 Base X/Z 修正，Y 继续随动。若起点已经近于粗接近间隙，不会为了回到 50 mm 而后退。
- 近场默认使用 **PBVS**：在 Base 系计算针尖相对地线孔的米制 Y/Z 偏差，叠加 Y 速度前馈。IBVS 仍保留为可选路线，使用去畸变图像坐标与 2×2 图像雅可比。斜视且留有间隙时，不把针尖和孔口像素重合视作对准。
- 对孔连续稳定后才允许沿 Base +X 推进。PBVS 以 `metric_tolerance_m` 判定对准，IBVS 以 `pixel_tolerance` 判定。偏差超限立即停止轴向推进。
- 界面可选择停止阶段：仅跟随、约 15 mm 预接近、近孔位、完整入孔。默认停在 `preapproach_hold`，便于先检查实际对准。完整入孔需显式选择。达到几何深度后持续同步，不松爪、不自动退出。
- 没有力控、卡滞识别和电气成功判据。`geometric_depth_reached` 不能替代实物插入成功，`physical_success_verified` 始终为 false。
- 离线回归使用合成投影和理想位置执行器，覆盖 IBVS/PBVS 完整状态流、预接近保持、仅跟随、像素或米制偏差超限、观测过期与工作空间。不是 MuJoCo 接触验收，也不代表真机插入已通过。

旧工厂 `insertion.onnx` 的适配器保留在 `LegacyGroundPointDetector`。模型已能通过 OpenCV DNN 加载，但先前 cam1 图片未检出，因此默认不依赖它，也不要求等待重新训练。人工点击负责初始化，之后由自然特征跟踪。白色面板纹理不足、反光或遮挡仍会使跟踪失败，须通过现场观察验证。

## 1. 重新标定当前相机

保持当前相机安装不变，使用固定标定板，手动移动机械臂采集具有位置、旋转变化的样本。

```bash
cd /home/ruiw/projects/ruiw/dynamic_plug_insertion
./start_ground_pin_ui.sh --calibrate
```

打开 `http://127.0.0.1:8051`，应看到实时图像、检测标定板、采集样本、计算并保存标定按钮。该入口使用仓库内的独立网页封装，复用 Control Center 的标定后端。若终端在修复前已经启动，请先 Ctrl+C 后重新执行命令，无需重新 colcon 编译。默认沿用标定程序的非对称 4×5 圆点板、20 mm 间距；必须与实际标定板一致，不一致时通过标定程序参数调整。求解并保存新的 `handeye_result.json`。结果须标明当前相机光学系（默认 `cam_0_color_optical_frame`）、`dobot_pulsa7`、眼在手上及 User 0 / Tool 0。脚本默认订阅 `/cam_0/color/image_rect_raw`，并对 `image_rect_raw` 使用投影内参 P 和零畸变（`--image-rectified`），标定与任务处理保持一致。

默认只做手动采样。半自动模式使用 `./start_ground_pin_ui.sh --calibrate --auto-motion`，先手动初始观察、生成预览，确认后自动低速采样、求解及独立验证，见 [半自动标定说明](AUTO_HAND_EYE_CALIBRATION.md)。先用固定插座、移动机械臂验证 Base 下插座位置稳定，再进行动态动作实验。

## 2. 手动预对孔与参考采集

```bash
./start_ground_pin_ui.sh
```

打开 `http://127.0.0.1:8766`，加载与当前 `--camera-namespace` 匹配的标定结果。手动把地线针摆到孔前，并保留可见间隙。第一版要求插入方向是 Base +X，面板局部 +Y 朝左、+Z 朝上，旋转偏离 Base 坐标不超过 8°。若实际安装不满足这个假设，先不要运行，需要调整为任意固定轴版本。

1. 保持机械臂和插座静止，完整面板、孔口、针尖均在当前相机画面中。
2. 冻结参考图，按顺序点击所选矩形面板的左上、右上、右下、左下、地线孔入口、地线针尖。
3. 输入**所选四角对应的实际宽、高**。界面预填 86 mm 只是输入示例，必须用实测值替换并确认。
4. 保存参考。参考图、孔口像素、粗面板位姿、相机内参和标定文件校验和一起保存在 `results/ground_pin_reference/<时间>/`。针尖相对 Tool 的偏移需单独写入 `tip_in_tool_m` 后才能观测。运行时孔每帧重测，针尖由法兰运动学更新。

改变抓持或相机安装后要重新测定 `tip_in_tool_m`。面板或相机变化时再更新参考。

没有额外硬编码初始关节位。每次从参考附近、同一姿态、针尖尚未入孔且插座可见的位置开始。工作空间以采集参考时 Tool 0 位置为中心，默认 ±100/120/60 mm。UI 图像显示绿色孔口、红色刚性针尖参考，斜视情况下两点在有间隙时可以不重合。

## 3. 观测与真机流程

先观察 `observation=observed`、反馈就绪、Base 插座坐标和速度是否合理，再点击“启动只计算”。只计算模式使用真实反馈计算命令但不发送，机械臂不会执行，因此不能用它验收完整运动；计算轨迹与静止机械臂偏差过大时会中止。

允许 UI 按钮触发真机动作需要显式启动：

```bash
./start_ground_pin_ui.sh --execute \
  --handeye /实际路径/handeye_result.json \
  --reference /实际路径/reference.json
```

这个命令仍不会立即运动。在 UI 点击“启动真机流程”才发送 ServoP。操作前结束旧跟随任务和其他控制器，机械臂已使能、空闲，User 0 / Tool 0，且起点与参考姿态一致。

默认 PBVS 且默认停在预接近位时，状态依次为 `following` → `coarse_approach` → `pbvs_approach` → `preapproach_hold`。选择完整入孔后才会进入 `inserting` → `inserted_following`。IBVS 近场状态名为 `ibvs_approach`。保持状态会继续同步跟随，不能把它理解为松爪/复位已完成。入孔后停跟随时应先停移动插座，再安排退出，避免机械接触下相对运动。

建议验证顺序：插座固定，PBVS 到约 15 mm 并检查实际对准；再到更近的近孔位暂停，检查偏差是否随距离变化；然后让插座沿 Y 移动，验证 PBVS 与速度前馈；最后才选择完整入孔。

“停止任务”、Ctrl+C、观测超过 400 ms、反馈过期、姿态改变、工作空间/跟踪误差超限、其他任务进入执行均会终止本任务运动。只有本程序实际发过指令才调用 Stop。目标连续性丢失超过 0.5 秒不自动重新跟随，停止后重新加载参考并核对选中目标。此初版没有规划级自碰撞/工装碰撞检查，局部工作空间不能替代现场可达性确认。

## 参数与日志

`scenarios/ground_pin_insertion/cam1.json` 保存运动和对孔参数。默认 `servo_mode=pbvs`、`stop_at=preapproach`、`hold_gap_m=0.015`。运动上限仍为跟随 25 mm/s、Z 修正 12 mm/s、接近 8 mm/s、入孔 2 mm/s、加速度 80 mm/s²；跟随 1.5 s，粗预接近间隙 50 mm、入口间隙 3 mm、目标深度 12 mm。深度必须按实际插头/插座测量设定，不能仅凭默认值用于真机。可用界面选项或 `--servo-mode`、`--stop-at` 覆盖默认模式。

每次任务单独保存在 `results/ground_pin_insertion/<时间>/`，包括 `metadata.json`、控制与视觉事件 `events.jsonl`、停止/中止后的 `summary.json`。视觉事件记录曝光时间、处理延迟、孔口像素、Base 坐标、Y 速度、内点数和重投影误差；控制记录命令、状态、间隙、几何深度和像素偏差。

依赖检查和离线回归：

```bash
./start_ground_pin_ui.sh --check
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m pytest -q -p no:cacheprovider tests/test_ground_pin_insertion.py
```

旧模型单图对比接口：

```bash
./start_ground_pin_ui.sh --inspect-image /实际路径/cam1.png \
  --legacy-model /home/ruiw/Desktop/AnyPlug/anyplug-AI/task_handle/src/compute_state/models/plug_center_delta/insertion.onnx
```

只读冒烟检查应能收到当前相机 RGB。未加载新标定时状态为 `need_handeye`，HTTP 运动请求被拒绝，未发送运动命令。
