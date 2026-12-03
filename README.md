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

## Robot Workspace Analyzer

新版离线工具入口为 `python -m rwa`，支持 Flexiv Rizon 4、Dobot PULSA 7、Aubo iS7。首次运行可用 `conda env create -f environment.yml` 创建独立的 `dynamic_plug_insertion` 环境；不需要激活环境，也不需要 ROS。现有 `run.sh` 不变。

```bash
rwa() { env -u PYTHONPATH -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 conda run --no-capture-output -n dynamic_plug_insertion python -m rwa "$@"; }
rwa robot list
rwa robot inspect --robot flexiv_rizon4
rwa workspace generate --robot flexiv_rizon4 --samples 100000 --seed 7 --resolution 0.025 --output results/rwa/rizon-example
rwa report --result results/rwa/rizon-example
rwa slice --result results/rwa/rizon-example --axis z --at 0.48 --output results/rwa/rizon-example/z048.png
rwa task analyze --robot flexiv_rizon4 --task rwa/examples/washer_line.yaml
rwa view --result results/rwa/rizon-example --port 8080
```

如果 `conda` 不在 `PATH`，将上述命令里的 `conda` 换成 `~/miniconda3/bin/conda`。`view` 仅监听 `127.0.0.1`，用浏览器打开终端显示的地址。`generate` 支持 `--method random` 和 `--workers 2`，省略 `--output` 会新建带时间戳的目录。

### 模型验证与三机对比

```bash
rwa robot validate --all
rwa compare --robots flexiv_rizon4 dobot_pulsa7 'aubo_is7(FT)' \
  --config rwa/examples/washer_comparison.yaml --task rwa/examples/washer_line.yaml \
  --samples 12000 --workers 2 --output results/rwa/washer-comparison
rwa robot import --id local_robot --urdf /path/to/robot.urdf --mesh-dir /path/to/meshes \
  --base base_link --flange flange --tcp-xyz-m 0 0 0.12 --tcp-quaternion-xyzw 0 0 0 1
```

验证命令报告模型来源、关节顺序及限位、模型和网格哈希、FK/IK 和 Jacobian 检查；存在网格不代表碰撞可用。导入只在通过检查后创建本地 YAML（`$RWA_REGISTRY` 或 `~/.local/share/rwa/robots`），引用原始模型，不复制或覆盖资产。可在命名环境中用 `python -m pip install -e . --no-deps --no-build-isolation` 安装 `rwa` 入口；仍需保留仓库内的模型资产。

对比产物包括每款模型的 NPZ、体素成员关系 `membership.npz`、XY/XZ/YZ 叠加切片及 JSON/CSV。任务文件的坐标在对比中解释为共享世界坐标；示例未假设实测基座位置。没有采到的体素不是不可达；`ik_not_found` 只表示本次局部求解未找到解。碰撞、连续轨迹、速度与动力学约束、动态插入窗口均不参与可行性判定。PULSA 7 是 CAD 派生模型，`aubo_is7(FT)` 对应的资产尚未确认是 FT 版本。详见[模型状态](ROBOT_ASSETS_STATUS.md)、[架构](ARCHITECTURE.md)与[实施计划](IMPLEMENTATION_PLAN.md)。

### 瞬时速度初筛

```bash
rwa speed --robot dobot_pulsa7 --q 0.1 0.1 0.1 0.1 0.1 0.1 --direction 0 1 0
rwa speed --robot dobot_pulsa7 --q 0.1 0.1 0.1 0.1 0.1 0.1 --twist 0.05 0.12 0 0 0 0
```

`--direction` 在保持姿态不变的条件下求最大速度；`--twist` 同时约束线速度与角速度，并报告关节利用率与瓶颈。输入在机器人基座坐标系表达，转动关节位置用弧度，移动关节位置用米。结果只适用于给定构型和模型速限；不检查位置限位处的持续运动、碰撞或连续轨迹。Rizon 4 缺少速度限值，返回 `unavailable`。

### 产线联动预览

使用上面的 `rwa` 函数将结果叠加到原有 `robot_web` 产线网页：

```bash
rwa station --result results/rwa/rizon-example --task rwa/examples/washer_line.yaml \
  --output robot_web/analysis/flexiv_rizon4.json
conda run --no-capture-output -n dynamic_plug_insertion python -m http.server 8781 \
  --bind 127.0.0.1 --directory robot_web
```

打开 `http://127.0.0.1:8781/?analysis=1`。蓝色为已观测体素（最多显示 30,000 个），绿／橙标记对应找到／未找到逆解的任务点。选中任务点后，产线按该点的 Y 坐标静态摆放，机械臂显示对应的逆解姿态；选择「原有回放」恢复播放控制。产线场景是名义工位，使用国标三孔和无摆动面板，不进行动态插入或碰撞验证。切换机型会加载对应的 `robot_web/analysis/<机型>.json`（如有）；导出命令不会覆盖已有文件。
