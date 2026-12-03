# 插座跟踪

默认订阅 /cam_0/color/image_rect_raw/compressed，向 /socket_tracking/observation 发布 JSON 字符串。请使用相机所在的 ROS 域。

在启动前，先让插座出现在指定矩形内。矩形以第一帧像素坐标 X Y W H 表示。

```bash
./run.sh --template-roi 402 216 45 70
ros2 topic echo /socket_tracking/observation
./run.sh --video /path/to/cam0.mp4 --template-roi 402 216 45 70
```

这组 ROI 来自 2026-12-01 的录像首帧。模板模式输出矩形中心，像素速度包含相机自身运动。匹配不明确时输出 valid=false。省略 --template-roi 可改用 task_handle 的插座关键点模型。两种模式都只发布观测。

## 横向闭环仿真

```bash
./run.sh --simulate --output simulation.csv
```

同一条合成轨迹对比纯比例与比例加速度前馈。仿真设定相机 20 Hz、观测延迟 100 ms，并模拟像素噪声、停走、反向和 0.65 s 遮挡。复用 `Tracker`，使用曝光时的模拟腕部位置补偿相机自运动。CSV 包含目标和 TCP 位置、跟随误差、速度指令、可见性和跟随状态。仿真直接生成像素观测，不运行模板匹配或连接机器人。

## 代码结构与离线工具

- `algorithms/{perception,estimation,control}` 包含相机检测、α–β 状态估计和横向速度控制。
- `workcells/washer_line/station.json` 保存名义工位几何尺寸。`scenarios/socket_follow/stop_restart.json` 保存启停、换向轨迹和遮挡时段。
- `simulation/kinematic` 运行横向闭环仿真与 Rizon 回放生成。`robot_models` 保存各机械臂的模型和模型专用脚本。`robot_web` 和 `view3d` 保留原有网页入口。
- `benchmarks/tracking` 在相同轨迹、噪声种子和遮挡条件下比较 纯 P 控制与带目标速度前馈的 P 控制。
- `analysis/workspace` 对三款机械臂按相同 TCP、固定姿态和关节限位检查沿途采样点。基座平移用米表示，沿名义工位坐标轴，安装朝向保持不变。每点记录时间、位置和姿态残差、关节限位余量。IK 未通过表示当前求解器未找到满足容差的解。
- `results` 保存本地实验输出，`tests` 保存基线回归测试。

在仓库根目录，使用已安装 NumPy 和 SciPy 的 Python 运行：

```bash
python -m benchmarks.tracking
python -m analysis.workspace
python -m analysis.workspace --mount-xyz 0.10 0 0
python -m unittest discover -s tests
```

两种工具分别将结果写入 `results/tracking/<时间>/` 与 `results/workspace/<时间>/`。工作空间报告用于安装位置初筛；碰撞、载荷、连续轨迹速度和相机可见性需另外验证。原有 `./run.sh --simulate --output simulation.csv` 继续可用。
