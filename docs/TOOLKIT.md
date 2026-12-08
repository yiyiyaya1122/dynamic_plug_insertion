# Robot Manipulation Toolkit 路线图

状态只使用四种：已验证、部分实现、待开发、受阻。动态抓取没有仿真运行结果，不记为已验证。

当前代码仍在仓库根目录的 `rwa/`、`tasks/`、`simulation/` 等包中。`python -m rwa`、`run.sh`、`python -m benchmarks.tracking` 和 `python -m tasks.dynamic_insertion` 保持原入口。目标包 `src/robot_manipulation_toolkit/` 尚未迁移。

## 两个任务

| 任务 | 初始条件 | 成功判据 | 状态 |
| --- | --- | --- | --- |
| Dynamic Insertion | 机械臂已持有圆柱销 | 真值有效插入深度、径向误差和保持时间同时满足。接触力只用于导纳和失败分类 | 部分实现。销孔闭环已验证；双针插头和洗衣机插座未做 |
| Dynamic Grasping | 腕部相机观察运动插头 | 撤离后的抓线状态校验通过。夹爪闭合命令不是成功 | 待开发。外部静态服务已盘点，本仓库没有抓取运行结果 |

两个任务共用坐标约定、工位 TCP、控制器库、产线参考和单次运行记录。插座观测、闭爪条件和插入成功条件分别留在各自任务里。

## 十三个工具

| 工具 | 代码 | 入口 | 状态 | 服务任务 | 验收 |
| --- | --- | --- | --- | --- | --- |
| 01 Dynamic Insertion Simulator | `simulation/mujoco/` | `python -m tasks.dynamic_insertion --demo moving` | 部分实现 | 插入；后端可给抓取复用，但抓取场景未加载 | 无界面销孔闭环已跑通。暂停、单步和腕部相机未做 |
| 02 Conveyor Emulator | `simulation/conveyor/trajectory.py` | 由插入场景的 `conveyor` 段调用 | 部分实现 | 插入载具；抓取载具未接 | 静止和匀速已验证。加减速、S 曲线、突停、量化、延迟和丢包未做，`stop_restart` 明确报未实现 |
| 03 Robot Controller Library | `algorithms/control/` | 插入策略调用 `AxisPID`、前馈和导纳 | 部分实现 | 两任务的跟随；插入已接柔顺 | PID、速度前馈 PID、导纳有测试和对比运行。MPC、阻抗、PBVS、IBVS 未做 |
| 04 Robot Controller Tuner | 无 | 无 | 待开发 | 两任务 | 尚无在线调参界面 |
| 05 Wrench Analyzer | `simulation/mujoco/wrench.py`，`analysis/dynamic_insertion/metrics.py` | 插入结果里的轴向力和横向力 | 部分实现 | 插入已记录；抓取未接 | 接触力、参考点换算和峰值有测试。调零、重力补偿、滤波和频谱未做 |
| 06 SE3 Viewer / TF Debugger | `interfaces/frames.py` | 单元测试 | 部分实现 | 两任务 | 变换、四元数和力矩换算已测。没有交互坐标树 |
| 07 Manipulation Recorder & Player | `recording/` | 每次插入运行写入 `results/dynamic_insertion/<run_id>/` | 部分实现 | 插入已记录 | NPZ 与 JSON 可回放判定。不是 HDF5，没有图像时间轴 |
| 08 Manipulation Benchmark | `benchmarks/tracking/`，`benchmarks/dynamic_insertion/` | `python -m benchmarks.tracking`，`python -m benchmarks.dynamic_insertion` | 部分实现 | 跟踪已回归；插入有单次对比；抓取未接 | 跟踪种子 7 保持原误差。插入对比是单次运行，不是胜率 |
| 09 Contact State Analyzer | `tasks/dynamic_insertion/state_machine.py`、`evaluator.py` | 在线估计判定与离线逐脚几何评分 | 部分实现 | 插入已用 | 保存在线/物理判定及混淆类别。保持仿真使用已有的运动学留置 |
| 10 Fault Injector | `tasks/dynamic_insertion/vision_loop.py`、`simulation/sensors/` | 场景 YAML 中的 `vision.faults`、`timing` 与 `force_sensor` | 部分实现 | 插入 | 覆盖相机延迟、遮挡、无效深度、丢帧、重复帧以及力觉延迟和饱和 |
| 11 Controller Auto Tuner | 无 | 无 | 待开发 | 两任务 | 没有搜索和复验 |
| 12 Robot Interface | `interfaces/messages.py`，`simulation/mujoco/plant.py` | 插入仿真消费速度命令 | 部分实现 | 当前只有 MuJoCo | 命令带时间戳和有效期。Flexiv、D405、真实夹爪和 ROS 2 未接入，抓取侧明确返回 `unsupported` |
| 13 Robot Workspace Analyzer Integration | `rwa/`，`analysis/workspace/` | `python -m rwa`，`python -m analysis.workspace` | 部分实现 | 三款机械臂的位姿筛选 | 同一工位 TCP 和插入姿态下，RWA 与两套回放正运动学一致。相机视野、碰撞和负载未认证 |

## 已核对的重复实现

- `rwa`、`robot_models/station_kinematics.py` 和 `simulation/kinematic/rizon_replay.py` 在相同关节角下给出相同 TCP。工具长度都来自 `workcells/washer_line/station.json` 的 `tool_z_m`，三份机器人注册也是 `[0, 0, 0.12]`。
- 洗衣机跟随姿态 `rwa/examples/washer_line.yaml` 的四元数与回放使用的旋转矩阵一致，工具坐标系的 +Z 指向世界 +X。
- 回放仍保留自己的连续选解、关节速度检查和网页导出。正运动学一致不等于两套逆解在整段轨迹上选出同一组关节角。
- 跟踪仿真 `simulate.py`、`run.sh --simulate` 和 `benchmarks/tracking` 没有改控制律。回归仍看种子 7 的跟踪误差。

## 动态抓取复用清单

只读核查了本机三个仓库，没有把它们的代码复制进本仓库，也没有启动 ROS 服务。

| 能力 | 位置 | 处置 | 适用条件 |
| --- | --- | --- | --- |
| 关键点检测与法兰位姿 | `grasp_line` 的 `/detect_keypoints`，服务类型 `ComputeGripLinePoint` | 接口适配 | 只接受眼在手外。输入为机器类别、抓取次数和深度范围；输出 `grasp_end_pose`、`grasp_start_pose`。当前订阅固定 Berxel RGBD |
| 抓取姿态策略 | `grasp_pose_strategy.py` 的 `decide_grasp_pose_strategy` | 直接复用 | 只决定洗衣机或烘干机第几次抓取的俯仰规则，不含运动预测 |
| 抓线状态校验 | `task_handle` 的 `StatusRecognition` | 直接复用为成功判据 | `S1` 表示抓线。返回值来自图像分类或关键点，不来自闭爪命令。动态场景未验证 |
| 大寰夹爪 | `anyplug/src/end_grip_dahuan`，服务 `ToolDahunnCtrl` | 接口适配 | `grip_position`、`rot_degree` 是命令。命令完成不能当成抓住 |
| 腕部 D405 | `d405_wrist.py` | 静态基线 | 已有腕部彩色相机启动。检查到的启动配置关闭了深度 |
| 手眼标定 | `grasp_line/src/calibration` | 静态基线，腕部结果受阻 | 目录中的结果是眼在手外 Berxel。没有找到可引用的腕部 D405 外参 |
| 行为树 | `anyplug/src/bt_task/task_server/behavior_trees` | 静态基线 | 现有插拔树没有动态跟随和闭爪时刻预测 |
| 模型权重 | `keypoint_detection_service/weights` | 受阻 | 本机有 PT、ONNX 和 TensorRT 文件。它们不属于本仓库，本次没有运行 |

本仓库的适配入口是 `tasks/dynamic_grasping/contract.py`。腕部眼在手上跟踪返回 `unsupported`。`GraspCommand.success` 只有在 `line_check_passed is True` 时成立。

## M2 验收用例

这些用例尚未运行。

| 用例 | 内容 | 通过条件 |
| --- | --- | --- |
| A | 静态抓取基线 | 坐标、TCP 与法兰、闭合、撤离和状态校验可复现 |
| B | 只跟随，目标沿基座 Y 运动 | 报告相对位置和速度误差、视野保持、观测过期；不发出闭合 |
| C | 已知观测延迟和闭合时间 | 比较最新观测与闭合时刻预测，并记录实际闭合时的相对位姿和速度 |
| D | 端到端 | 使用 D405 或录像，分别报告感知、跟随、闭合和撤离保持 |
| E | 短时丢失、抓空或撤离掉落 | 记录失败阶段。夹爪已闭合而校验未通过时，任务失败 |

观测来源必须标成 `ideal`、`sim_camera`、`recording` 或 `real_camera` 之一。

## M1 已运行命令

环境是 `dynamic_plug_insertion`。每次运行前清除 `PYTHONPATH` 和 `LD_LIBRARY_PATH`。

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 \
  ~/miniconda3/bin/conda run --no-capture-output -n dynamic_plug_insertion \
  python -m tasks.dynamic_insertion --demo follow
```

把 `follow` 换成 `static`、`moving`、`compare`、`rim-failure`。配置分别是 `scenarios/dynamic_insertion/` 下的 `follow.yaml`、`static_insert.yaml`、`moving_insert.yaml`、`compare.yaml`、`rim_failure.yaml`。几何来自 `workcells/washer_line/pin_socket.json` 和 `station.json`，机械臂来自 `robot_models/flexiv_rizon4/`。

对应结果目录：

- `results/dynamic_insertion/20261203-150822-947548-follow`
- `results/dynamic_insertion/20261203-150826-285514-static_insert`
- `results/dynamic_insertion/20261203-150829-890513-moving_insert`
- `results/dynamic_insertion/20261203-150833-578394-rim_failure`
- `results/dynamic_insertion/20261203-150835-904358-compare`

匀速跟随在 1.00–3.00 秒的位置 RMSE 为 0.12 mm，相对速度 RMSE 为 0.16 mm/s。静态插入和移动插入的最终有效深度都是 12.00 mm。孔沿失败的原因是 `blocked_on_socket_face`，最终有效深度为 0。对比中 PID 停留在同步，前馈 PID 完成插入；这是同一条件下各一次运行。

当前三脚三孔仿真、真实观测边界及复现命令见 [仿真可信度](SIMULATION_CREDIBILITY.md)。上方运行目录和数据保留为早期基线。
