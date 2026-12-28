# D405 插座跟踪、6D 位姿与测速

节点订阅腕部 D405 和可选的机械臂反馈，发布感知结果。默认锁定画面右侧的五孔组合面板，位姿原点是下方三孔中心在面板平面上的几何中心。可用 `--side left` 选择左侧面板。单独运行感知节点时只发布观测。使用真机 UI 时可以通过网页启动机械臂运动。

## 一键打开真机跟随 UI

先启动 D405 的 cam0 驱动和 PULSA 7 驱动。在本机双击桌面“AnyPlug D405 动态跟随”，或在任意目录执行以下命令。

```bash
/home/ruiw/projects/ruiw/dynamic_plug_insertion/start_tracking_ui.sh
```

脚本自动加载 ROS 2 Humble、控制中心及 Dobot 工作区和 18 点手眼标定，网页只监听本机 http://127.0.0.1:8765 。默认使用 ROS 域 0，首次选择画面右半边最靠右的面板。重复打开复用原会话，不改变已锁定的目标。脚本不启停驱动，不使能或自动移动机械臂。先看相机及反馈状态，再用“Dry-Run 预演”核对方向与范围。确认可运动后点击“启动真机动态追踪 (ServoP)”。关闭浏览器不会停止跟随，退出前先“平滑停止”，确认停止后再在原终端按 Ctrl+C。

- `--left` 在新会话中选择左侧面板，`--no-browser` 只启动服务，`--check` 只检查依赖和手眼文件。
- 环境变量 `ANYPLUG_CONTROL_CENTER`、`D405_HANDEYE`、`D405_UI_PORT` 可覆盖控制中心目录、手眼文件和端口。默认手眼文件位于本机 `results/static_socket_inputs/pulsa7-cam0-18-samples.json`，该目录不随 Git 分发。更换腕部安装或工具后请先复核标定。

## 用当前 cam0 启动

在本机仓库根目录执行。ROS Domain 随相机驱动配置，当前现场相机在 Domain 0。

```bash
cd /home/ruiw/projects/ruiw/dynamic_plug_insertion
source /opt/ros/humble/setup.bash
source /home/ruiw/projects/ruiw/AnyPlug-Control-Center/install/local_setup.bash
ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -m tasks.socket_tracking --debug-image
```

需要 ROS 2、`cv_bridge`、`message_filters`、OpenCV、NumPy 和 SciPy。RealSense ROS 消息包提供出厂深度到彩色外参，也可以从 TF 获取。以上工作区 setup 提供 RealSense 与 Flexiv 消息类型。

在相同 ROS Domain 的另一个终端查看结果。

```bash
ros2 topic echo /socket_tracker/status
ros2 topic echo /socket_tracker/pose_camera
ros2 topic echo /socket_tracker/twist_camera
rqt_image_view /socket_tracker/debug_image
```

状态里的 `observed` 表示当次图像成功估计了位姿。线速度和角速度分别使用 m/s 和 rad/s。速度窗口默认 0.30 s，可用 `--velocity-window` 调整。出现遮挡、RGB-D 失配或面板拟合失败时，查看 `status`。视觉身份丢失超时后，重新把目标放在启动时选定的画面侧，再调用：

```bash
ros2 service call /socket_tracker/reset std_srvs/srv/Trigger '{}'
```

## 基座系速度

相机系速度包含腕部相机自运动。要测插座相对产线的速度，指定真实基座 TF 名称，例如 `--base-frame world`。节点查询彩色图像曝光时刻的 `T_base_color_optical`，先变换每一帧位姿再拟合速度。`/socket_tracker/pose_base`、`/socket_tracker/twist_base` 和状态中的 `line_speed_m_s` 由此得到，`--line-axis` 默认为 +Y。

也可使用明确指定的眼在手上标定和带时间戳的反馈：

```bash
/usr/bin/python3 -m tasks.socket_tracking --base-frame world \
  --handeye /absolute/path/to/verified/handeye_result.json \
  --tcp-topic /robot/feedback_arm_tcp
```

此模式使用曝光前后的 TCP 反馈插值，再乘 `T_tcp_camera`。默认采用 Flexiv `FlexivTcpState`，普通 `PoseStamped` 可使用 `--tcp-type pose-stamped`。应先确认标定对应当前相机安装、反馈 TCP 和光学系。标定文件与当前驱动的光学帧名称仅有命名差别时，可显式指定 `--handeye-camera-frame cam0_color_optical_frame`。基座变换在该帧不可用时，相机系输出继续更新，基座系发布等待有效数据。

## 坐标与当前适用范围

- 节点使用实机 CameraInfo。默认 RGB-D 曝光时间差上限为 12 ms，位姿年龄上限为 250 ms。原始深度像素经出厂外参投到彩色光学系。`16UC1` 默认每单位 1 mm，`32FC1` 使用米。其它相机可指定命名空间、图像及 CameraInfo 话题，并提供对应光学 TF。
- 从白色面板轮廓和五个插孔验证目标身份。从 RGB 轮廓计算面板方向，深度用于确定平面的距离。再把下方三孔投影到该平面，取三孔交点的平均值为原点。从插头侧正视面板，插座局部 +X 指入面板，+Y 向左，+Z 向上。四元数使用 ROS 的 XYZW 顺序，`PoseStamped.header.frame_id` 仍指明相机光学系或机械臂基座系。
- ROS 状态和新采集的运行摘要使用 `socket_frame_convention: x_in_y_left_z_up` 标记此约定。旧版的面板原点和法向相同，局部 Y 和 Z 的方向相反。基座系位置与速度、手眼外参和跟随控制参数保持原有定义。旧日志的 3D 回放会转换局部俯仰和偏航，原始采样及历史曲线仍保留录制时的符号。
- 输出代表外面板近似位姿。孔口相对面板的轴向偏移和实际插头 TCP 需要单独标定。当前布局检测针对这类竖直安装的五孔组合面板，可覆盖横移和有限的俯仰、偏航。大角度、遮挡、反光和换面板型号需要用实拍数据重新验收。
- `plane_rms_m` 是深度内点对估计平面的残差。绝对位姿误差、动态测速误差和可跟踪最大速度需要用独立参考数据测量。

## 验证 1 固定插座、手动移动腕部

复用当前相机和机械臂驱动。PULSA 7 的标定文件需要包含 `dobot_user0`、`dobot_tool0` 和当前彩色光学帧。在仓库根目录执行：

```bash
source /opt/ros/humble/setup.bash
source /home/ruiw/projects/ruiw/AnyPlug-Control-Center/install/local_setup.bash
source /home/ruiw/projects/ruiw/AnyPlug-Control-Center/install/dobot/local_setup.bash
ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -m tasks.socket_tracking \
  --tcp-type dobot-feed --handeye /absolute/path/to/handeye_result.json \
  --validate-static-socket 30 --debug-image
```

1. 固定插座，把选定的面板放在画面内。默认锁定右侧，可加 `--side left`。启动后保持腕部静止，等终端显示 **Baseline ready**。
2. 在 30 秒内手动改变腕部位置和姿态，保持插座可见，最后再停稳几秒。可以分开做平移和转动。该程序只读取相机与反馈，不发布运动。
3. 查看 `results/static_socket/<运行目录>/summary.json`。重点对比 `during_motion` 和 `after_motion` 的基座系位置与姿态误差、表观线速度与角速度。报告同时记录未补偿的相机系变化、RGB-D 帧与基座位姿缺失数、位姿更新间隔。逐帧数据在同目录的 `observations.jsonl`。

PULSA 7 的实时反馈缺少 User/Tool 编号时，节点会在腕部停稳后，用只读 `GetPose(user=0, tool=0)` 核对实时位姿，再使用实时流插值。测试期间保持控制器坐标系不变。Dobot 时钟通过反馈接收时间映射至本机 ROS 时间，偏移估计包含传输和处理延迟。如果独立量测得到额外反馈延迟，可用 `--dobot-feedback-delay-ms` 显式补偿。报告里的误差以本次起始基线为参考，用于检查固定目标在腕部运动中的一致性。

### PULSA 7 自动走一个小行程

给上一条验证命令追加 `--dobot-sweep-y-mm 15` 可预览基座 +Y 方向 15 mm 的直线路径和返回位置。用负值可预览 -Y。确认预览中的位置、工具和电缆的运动范围及实际通道余量，并确保没有其他任务控制机械臂，再追加 `--execute-dobot-sweep`。

自动模式采稳基线后，使用 `MovL` 在 User 0 / Tool 0 中保持 X、Z 和姿态，沿指定方向平移，到位停留约 1 秒，再沿原路回到起点并停留。默认速度 15 mm/s，可用 `--dobot-sweep-speed-mm-s` 调整。机械臂需要处于已使能空闲状态，程序不切换使能。反馈过期、目标持续丢失、偏离路径、控制器拒绝或按 Ctrl+C 时，程序退出往返并请求 `Stop`。预览用于确认起点和视野；工位通道由现场确认。

固定插座模式允许在丢锁后用基座系起始点投影回彩色图，在检测结果中重新锁定同一面板。投影只用于选目标，记录的位姿依然来自该帧的 RGB-D 测量。报告会记录重捕获次数及运动中缺失基座位姿的帧数。

## 验证 2 机械臂固定、插座沿基座 Y 往返移动

保持机械臂静止（User 0 / Tool 0），手动沿基座 Y 轴往返移动插座，覆盖匀速、反向和停顿。如果已知实测行程或单程时间，可一并传入作对照：

```bash
ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -m tasks.socket_tracking \
  --tcp-type dobot-feed \
  --handeye results/static_socket_inputs/pulsa7-cam0-18-samples.json \
  --validate-moving-socket 30 \
  --reference-stroke-mm 100 --reference-leg-time-s 4.0 --debug-image
```

1. 启动后保持机械臂与插座静止，等待 **Baseline ready**。
2. 30 秒内手动沿基座 Y 轴往返移动插座，包含 `+Y`/`-Y` 匀速段、转向和停顿段。
3. 查看 `results/moving_socket/<运行目录>/summary.json`：
   - `arm_fixity`：检查测试期间机械臂是否保持固定。
   - `moving_analysis.stroke` / `legs` / `velocity_accuracy`：实测行程、各单程匀速段估计速度与参考速度误差、逐帧在线速度与零相位中心差分速度的 RMS/p95 误差。
   - `moving_analysis.stop_delay` 与 `reversal_delay`：插座实际停稳后速度估计归零延迟（秒）、停稳瞬间残余速度、反向过零延迟。
   - `moving_analysis.frame_timing` 与 `valid_observation_rate` / `valid_velocity_rate`：丢帧间隙、观测有效率与速度输出率。
   - `moving_analysis.socket_orientation_delta_deg`：同步记录相对基线的 roll / pitch / yaw，供阶段 3 后续逐轴姿态修正参考。

如果测试结束后再补充实测行程与时间，可用离线重分析命令更新报告：

```bash
/usr/bin/python3 -m tasks.socket_tracking.moving_validation \
  results/moving_socket/<运行目录> \
  --reference-stroke-mm 100 --reference-leg-time-s 4.0
```

## 验证 3 两者都动：单轴基座 Y 闭环伺服

固定末端 X、Z 和姿态，锁定初始相对 Y 偏置以保持观察距离，只沿基座 Y 跟随。控制律采用插座速度前馈 + Y 向位置误差比例反馈，并通过连续 `ServoP` 更新目标；观测过期或目标丢失时按 `--y-stop-decel-mm-s2` 平滑减速停住，同时记录插座俯仰（pitch）与偏航（yaw）暂不介入姿态控制。

阶段 3 默认在两次 RGB-D 确认之间用 RGB 光流跟踪当前插座面板内的特征，按图像曝光时的手眼变换和腕部位姿换算为基座 Y。光流只更新位置反馈，速度前馈仍取 RGB-D 的基座系测速。每个光流样本最多使用 120 ms，每次 RGB-D 锚定最多桥接 240 ms。短时深度无效时，只有同一面板仍匹配光流且样本新鲜才续跟。基座身份不匹配、目标丢失或超出时限后，仍由 RGB-D 连续三帧确认原插座才能恢复跟随。

网页的「观测延迟」会显示当前使用 RGB 光流还是 RGB-D。日志中查看 `servo_log.jsonl` 的 `position_source` 和 `summary.json` 的 `position_source_counts`。启动时可加 `--no-rgb-fast-feedback` 回到原先的 RGB-D 单路反馈。

**先做 Dry-Run 预览**（不下发任何机械臂运动指令，完整记录控制输出、限幅与方向）：

```bash
ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -m tasks.socket_tracking \
  --tcp-type dobot-feed \
  --handeye results/static_socket_inputs/pulsa7-cam0-18-samples.json \
  --follow-y-seconds 25 --y-limit-mm 40 --y-max-speed-mm-s 30 --debug-image
```

确认 Dry-Run 的 `results/y_servo/<运行目录>/summary.json` 与 `servo_log.jsonl` 方向、幅值和工位通道安全后，再追加 `--execute-y-servo` 开启实机 `ServoP` 闭环：

```bash
ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -m tasks.socket_tracking \
  --tcp-type dobot-feed \
  --handeye results/static_socket_inputs/pulsa7-cam0-18-samples.json \
  --follow-y-seconds 25 --y-limit-mm 40 --y-max-speed-mm-s 30 \
  --y-kp 2.5 --y-ff-gain 1.0 --servo-period-s 0.04 \
  --execute-y-servo --debug-image
```

安全护栏：
- 仅在机械臂处于使能空闲（mode 5）且无外部任务占用时启动；结束或按 Ctrl+C 时自动减速/调用 `Stop`。
- 末端被严格限制在初始 `X/Z ± 6 mm`、姿态 `± 1.5°` 与初始 `Y ± --y-limit-mm` 安全走廊内。
- 若遮挡、候选不唯一或观测过期，速度按 `--y-stop-decel-mm-s2` 平滑归零。动态跟随使用首次锁定的插座作为身份参考，`--side` 用于首次选择。
- 用最后可信的基座系位姿和 Y 向速度短时预测，检查候选的 Y 位移、X/Z 偏差、姿态和速度连续性。候选唯一且连续至少 3 帧通过，并且控制器进入保持状态后，才恢复跟随。超过最后可信观测后 0.65 秒的身份确认窗口，保持停止，由操作员结束本次跟随并重新选择目标。逐帧日志的 `identity` 记录拒绝原因、确认帧数和 Y 预测值。
- 报告 `summary.json` 输出 Y 跟踪误差（`y_error_mm`）、前馈/反馈分量、减速停住次数、固定轴检查（`fixed_axes_check`）和全程记录的插座 `pitch_deg` / `yaw_deg`。

## 实时追踪 Web UI 控制台（真机一键启停 + PULSA 7 真实 CAD 3D 仿真 + 日志回放）

浏览器打开 `http://127.0.0.1:8765`，使用 `robot_models/dobot_pulsa7` 真实 STL CAD 模型在 WebGL 中渲染 6 轴 PULSA 7 机械臂、腕部 D405 相机视锥和移动五孔插座：

1. **真机常驻模式（推荐，在 UI 里一键启动/停止真机动态追踪）**：
```bash
ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 /usr/bin/python3 -m tasks.socket_tracking \
  --tcp-type dobot-feed \
  --handeye results/static_socket_inputs/pulsa7-cam0-18-samples.json \
  --ui-host 127.0.0.1 --ui-port 8765 --debug-image
```
启动后机械臂保持待命不运动；在网页顶部直接点击 **▶ 启动真机动态追踪 (ServoP)**（或 **Dry-Run 预演**）即可开始单轴 Y 跟随，随时点击 **■ 平滑停止** 或 **⛔ 急停 (Stop)** 停止，支持运行中实时微调前馈 `FF`、比例 `Kp`、最大跟速和位置死区（消除静止微晃），并可多次重复启停无需重启终端。

2. **离线 3D CAD 仿真与历史回放模式**（不连接硬件，直接测试 6 轴 CAD 仿真或回放 `results/` 日志）：
```bash
/usr/bin/python3 -m tasks.socket_tracking.dashboard --offline --port 8765
```
