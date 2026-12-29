# Dynamic Plug Insertion

本仓库提供插座感知、数据回放和算法仿真。生产任务的行为树、运动控制、TCP 和手眼标定管理由 AnyPlug-Control-Center 负责。历史实验工具仍含真机运动选项，不能与现场控制器同时运行。

## 独立感知节点

在 ROS 2 Humble 中加载包含 `anyplug_interfaces` 的环境，或设置 `ANYPLUG_INTERFACES_SETUP` 指向接口包的 `local_setup.bash`。开发机也支持从相邻控制工程的默认安装位置加载接口包。无需启动 Task Server 或加载控制节点。

```bash
./start_dpi_perception.sh --camera-namespace /cam_0
```

节点接收 RGB、对齐深度、相机内参和可选的 `/anyplug/perception/mode`，向 `/anyplug/perception/socket_target` 发布带曝光时间戳的 `SocketTargetObservation`。每个目标话题只使用一个有效的感知来源。

## 插座跟踪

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
```

如果 `conda` 不在 `PATH`，将上述命令里的 `conda` 换成 `~/miniconda3/bin/conda`。工作空间点云在下方的整线网页查看。`generate` 支持 `--method random` 和 `--workers 2`，省略 `--output` 会新建带时间戳的目录。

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

打开 `http://127.0.0.1:8781/replay.html?analysis=1`。蓝色为已观测体素（最多显示 30,000 个），绿／橙标记对应找到／未找到逆解的任务点。选中任务点后，产线按该点的 Y 坐标静态摆放，机械臂显示对应的逆解姿态；选择「原有回放」恢复播放控制。产线场景是名义工位，使用国标三孔和无摆动面板。切换机型会加载对应的 `robot_web/analysis/<机型>.json`（如有）；导出命令不会覆盖已有文件。

### 双工位插拔循环

运行 `python -m rwa dynamic serve --bind 127.0.0.1 --port 8782`，打开 `http://127.0.0.1:8782/`。
网页可调整两工位间距、基座平移、上下层速度与相位、归线耗时和循环圈数。
插拔工位目前放在同一条直线段。两台机器人各自占用和复位，循环按洗衣机与插座固定配对。
插入光电检测下层洗衣机，拔出光电检测同一配对的上层插座载具。两者各自布置在对应作业区上游，默认提前 0.18 m，可在工位 YAML 中调整。抓线与归线使用洗衣机正面操作面板的线夹上的插头位置。
两个工位分别选择机型。网页根据排程与采样逆解插值演示抓线、插入、拔出和归线，支持跳转到动作并切换工位特写。阶段时长标明配置估算或仿真来源。播放默认 5 倍速并跳过两工位同时空闲的时段，可关闭“跳过”看完整的产线时序。
固定姿态 IK、窗口、速度与碰撞分别报告。线缆只筛查接合段两载具的沿线相对位移。

离线复现（将 `normal` 换为 `bottleneck`、`stop_restart` 或 `relative_limit`）：

```bash
python -m rwa.dynamic.insert_unplug --input scenarios/dynamic_reachability/normal.json --output /tmp/dra-normal.json
```

旧的插座跟随和 MuJoCo 回放入口为 `/replay.html`。双工位网页调用
`POST /api/dynamic/insert-unplug`，单工位 API 仍可独立调用。

### 动态作业窗口

在同一预览页展开「动态作业窗口」。光电触发后的时间窗由 `python -m rwa dynamic` 计算，网页只读取结果，并插值结果里的轨迹点。抓取区和插入区画在现有环线轨道上。

```bash
rwa dynamic analyze --scene rwa/examples/schematic_window.yaml \
  --event rwa/examples/schematic_event.json --output robot_web/dynamic/schematic.json
rwa dynamic analyze --scene workcells/washer_line/dynamic_window.yaml \
  --event rwa/examples/photo_event.json --output robot_web/dynamic/flexiv_rizon4.json
rwa dynamic serve --bind 127.0.0.1 --port 8781
```

单工位历史页面：`http://127.0.0.1:8781/replay.html`。算法在这里看阶段和窗口；硬件改基座平移、相位和洗衣机速度，看沿轨道的可达长度以及这段长度能分到的时间。原来的插座跟随收在页面下方。没有分析服务时，页面仍显示已写出的 JSON，来源标为「模拟」或「回放」。`serve` 同时提供页面、`POST /api/dynamic/analyze` 和 `POST /api/dynamic/cycle`。示意图案例是 950 mm、250 mm/s：整段穿越 3.8 s，任务 3.0 s，启动余量 0.8 s；进入 300 mm 后剩余穿越 2.6 s。

「播放十二台插完」让环线上的 12 台依次经过同一只光电。每台从抓线做到插入、松爪和退出，机械臂复位后才能接下一台。光电是下层轨道上的固定光束，基准点每经过一次触发一次。过程较长时播放自动用 30 倍速。机械臂姿态是各阶段的固定逆解，不是一条 MuJoCo 连续抓线轨迹。

```bash
rwa dynamic cycle --scene workcells/washer_line/dynamic_window.yaml \
  --event rwa/examples/photo_event.json --output robot_web/dynamic/cycle_flexiv.json
```

工位场景沿抓取、预插、插入和退到位姿做固定姿态逆解。Rizon 4 没有速度限值，速度检查保持未验证；碰撞和线长在未配置时也保持未验证。同步对准和插入时长来自 `benchmarks/dynamic_reachability/station_moving_phases.json`，对应已有工位插入记录。该记录在 success 结束，松爪和退离使用 MuJoCo 任务策略中的固定时长，不是这条记录里的采样。抓取、带线转运和关节复位是配置估算。关节复位只计入机械臂占用，不计入作业窗口。急停按现有任务策略中止推进并撤离，不另计作业时间。切换页面上的机型或线速后，旧结果标为已过期；分析服务在线时按新线速重算。

工具库的十三项能力、两个任务和抓取复用清单见 `docs/TOOLKIT.md`。

# 动态插入仿真

第一阶段在 MuJoCo 中仿真 Flexiv Rizon 4 持圆柱销，跟随并柔顺插入沿产线运动的孔。销是圆柱杆加同半径半球头，孔是有径向间隙的多边形直孔。只让销和插座碰撞。控制器不依赖 MuJoCo；产线用 slide joint 的速度执行器驱动，接触期间不覆写插座位姿。

已有 `dynamic_plug_insertion` 环境时补装 MuJoCo。新建环境直接使用 `environment.yml`。

```bash
~/miniconda3/bin/conda env create -f environment.yml
~/miniconda3/bin/conda run -n dynamic_plug_insertion python -m pip install 'mujoco==3.3.6'
insert() { env -u PYTHONPATH -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 ~/miniconda3/bin/conda run --no-capture-output -n dynamic_plug_insertion python "$@"; }
```

`conda` 已在 `PATH` 时，把上面的可执行文件换成 `conda`。四条 Demo 和失败案例都从仓库根目录运行，结果各自写入 `results/dynamic_insertion/<运行目录>/`。

```bash
insert -m tasks.dynamic_insertion --demo follow
insert -m tasks.dynamic_insertion --demo static
insert -m tasks.dynamic_insertion --demo moving
insert -m tasks.dynamic_insertion --demo compare
insert -m tasks.dynamic_insertion --demo rim-failure
```

对应配置是 `scenarios/dynamic_insertion/` 下的 `follow.yaml`、`static_insert.yaml`、`moving_insert.yaml`、`compare.yaml` 和 `rim_failure.yaml`。三脚与三孔的仿真尺寸来自 `workcells/washer_line/cn3_socket.json`，面板和工具长度来自 `workcells/washer_line/station.json`，插入姿态与 `rwa/examples/washer_line.yaml` 相同。匀速跟随插入也可以直接指定场景：

```bash
insert -m tasks.dynamic_insertion --scenario scenarios/dynamic_insertion/moving_insert.yaml
insert -m analysis.dynamic_insertion results/dynamic_insertion/<运行目录>
insert -m tasks.dynamic_insertion --scenario scenarios/dynamic_insertion/compare.yaml --controller pid_velocity_feedforward --repeats 5
```

`analysis` 从同一次运行的 `streams.npz` 重算指标。`--repeats` 的成功率写在单独的 `repeat_summary.json`，不和单次 `metrics.json` 混用。世界坐标原点是名义机器人基座；四元数为 `xyzw`。插座 Y 来自传送带编码器加工位模型，2 mm 或 10 mm 的安装偏差不进入观测。力控使用接触合力，MuJoCo 站点传感器含关节约束力，只作原始记录。启停轨迹模式 `stop_restart` 已保留但本版不执行。

# MuJoCo 整线播放

同一段视频里依次播放环线流动、三款机械臂的跟踪回放、三种插座和插头，以及移动销孔的物理插入。洗衣机和面板用与网页相同的环线尺寸，外形做了简化。机械臂使用现有网格。

有显示器时直接打开 MuJoCo 窗口，依次播放环线、跟踪和插入。关闭窗口即停止。

```bash
insert -m simulation.mujoco.line_player
```

只要视频、不弹窗口时加 `--video`。文件在 `results/line_show/<运行目录>/line.mp4`。

正式任务仿真的后端是 MuJoCo。`insertion_bench` 只有销和孔；`station` 在同一物理插座外加整线展示。历史横向跟踪仍是运动学基线。

```bash
insert -m benchmarks.mujoco_tracking --scene insertion_bench
insert -m tasks.dynamic_insertion --demo follow --scene station
insert -m benchmarks.tracking
insert -m analysis.dynamic_insertion.web_export results/dynamic_insertion/<运行目录>
```

导出的运行出现在整线网页的「MuJoCo 运行」列表。网页的播放、暂停和拖动只改变观看进度。

腕部相机 cam0 当前使用仿真观察位姿，装在法兰上，光轴沿法兰 +Z，以便看见测速色块。2026-11-24 的实测 `T_tcp_camera` 仍留在 `workcells/washer_line/calibration/cam0_d405/`，该位姿在 55 mm 跟随间隙下看不到色块。同一套估计器和插入策略用于仿真、录像回放和 ROS 2 影子输出。

```bash
insert -m tasks.dynamic_insertion --demo follow --observation-source encoder
insert -m tasks.dynamic_insertion --demo follow --observation-source vision_shadow
insert -m tasks.dynamic_insertion --demo follow --observation-source vision
insert -m tasks.dynamic_insertion --demo moving --observation-source vision
insert -m tasks.dynamic_insertion --demo follow --observation-source vision --camera-id cam_fixed
insert -m tasks.dynamic_insertion.replay_vision recording.npz --camera-json camera.json
insert -m tasks.dynamic_insertion.ros2_shadow
```

### 三孔插座的视觉测速

在仓库根目录激活 `dynamic_plug_insertion` 环境。无显示器时使用 `MUJOCO_GL=egl`。

```bash
export MUJOCO_GL=egl
python -m tasks.dynamic_insertion --scenario scenarios/dynamic_insertion/cn3_follow.yaml
python -m tasks.dynamic_insertion --scenario scenarios/dynamic_insertion/cn3_follow.yaml --feature-method holes_s3 --strict-model
python -m benchmarks.dynamic_insertion.socket_speed --speed 0.012
```

`cn3_follow` 默认依据三孔的形状和排列定位，利用孔边亮面拟合深度，在 base 坐标系估计 Y 向速度。相机参数及其来源见 `workcells/washer_line/cameras.yaml`。用于识别的三孔与正式任务中的碰撞孔使用同一份几何。

`holes_s3` 通过独立的 `keypoint_detection` 环境复用相邻 `task_handle` 仓库的 S3 权重及预处理、解码和 NMS。检测框限制三孔搜索范围，S_left/S_right 用于置信度检查。默认允许模型未检出时回退到孔形检测。严格模式将模型未检出计为无效观测。多插座画面可通过归一化的 `vision.feature.search_roi_xyxy` 选择目标区域。

测速基准以同一编码器控制轨迹对比三孔几何、严格 S3、绿色特征和编码器。结果写入 `results/socket_speed/<批次>/comparison.json`。逐帧检测来源见 `streams.npz` 中的 `vision_feature_reason`。新增插座类型时，在相机配置注册对应参数，并在 `SOCKET_LAYOUTS` 注册孔位排列。仿真使用新面板时还需提供其渲染几何。

### 三脚三孔接触与产线工况

正式任务使用三枚矩形插脚、对应孔壁和孔底限位。当前尺寸为仿真假设。每次运行记录四阶段、各脚的有效深度和接触力。成功后依次张开夹爪、将就位插头留在随产线移动的插座上、沿插入轴退到安全距离，再用关节执行器回到启动关节位。失败时夹持插头撤离。留置阶段使用固定于插座的仿真约束，尚未验证插座锁止或摩擦保持力。

```bash
export MUJOCO_GL=egl
python -m tasks.dynamic_insertion --demo moving --scene station
python -m tasks.dynamic_insertion --demo moving --scene station --conveyor-profile stop_restart
python -m tasks.dynamic_insertion --demo moving --scene station --conveyor-profile emergency_stop --event-at 3.08
python -m benchmarks.dynamic_insertion.conveyor_profiles
```

可选产线曲线为 `static`、`constant_velocity`、`variable`、`stop_restart` 和 `emergency_stop`。场景文件的 `conveyor` 段可设置事件时间 `event_s`、加减速时长 `ramp_s`、停线等待 `dwell_s` 和急停减速度 `brake_decel_m_s2`。这些曲线驱动 MuJoCo 滑台执行器；日志分别记录参考线速和实际速度。急停由仿真事件触发，任务停止轴向推进并撤离。

使用以下单次运行查看四个阶段及成功复位。图像窗口状态栏显示当前阶段，运行结束后保留末帧。

```bash
MUJOCO_GL=egl python -m tasks.dynamic_insertion --demo moving --scene station   --observation-source vision_shadow --feature-method holes_geometry --show-camera
```

`streams.npz` 同时记录夹爪开度、释放时刻、插头与插座位姿、逐脚深度、关节目标及实际关节角。结果中分别给出插头留置深度和末端复位误差。

### 高速跟随演示与 MuJoCo 可达点

`fast-moving` 以 24 mm/s（1.44 m/min）运行线体。机械臂从落后 10 mm 开始追赶，横向误差达到门槛并连续保持 1.5 s 后才接近。默认 `moving` 保持原工况和验收时序。

```bash
MUJOCO_GL=egl python -m tasks.dynamic_insertion --demo fast-moving --scene station \
  --observation-source vision_shadow --feature-method holes_geometry --show-camera --rwa-overlay
```

在原生 MuJoCo 窗口按 K 开关 RWA 可达点。采样平面位于接近目标的世界 X 位置，固定当前任务 TCP 姿态。在关节限位内找到逆解的点用绿色表示，有限次求解未找到解的点用橙色表示。运行目录的 `rwa_overlay.json` 记录每点的逆解结果和残差。点位筛选的范围限于固定姿态下的 IK，连续运动与碰撞需要分别验证。

### 观测闭环与力觉模式

使用 `--force-sensor-mode compensated_ft_sensor` 运行 MuJoCo 六维传感器闭环。默认 `ideal_contact` 保留既有对照试验。运行记录同时保存在线判定、离线逐脚评分、传感器时间戳和力觉通道。配置、验证数据和后续计划见 [仿真可信度](docs/SIMULATION_CREDIBILITY.md)。

### 实机 D405 插座跟踪

腕部相机节点可发布五孔组合面板下方三孔的 6D 位姿、速度和跟踪状态。启动、调试以及基座系测速配置见 [实机 D405 插座跟踪](docs/LIVE_SOCKET_TRACKING.md)。

## 双臂安规与上方随动接插

在环形产线的同一外侧安装 R1 Flexiv Rizon 4 和 R2 Dobot PULSA 7。上方随动箱与下层洗衣机同启同停。默认演示两轮。R1 从敞顶洗衣机顶边夹起插脚朝上的插头，提线、移出和转向后水平插入安规座。R2 完成探针压触后转插上方插座。用 `--camera r1` 查看取线动作，按 5 查看顶部走线。定位使用场景已知位姿，夹持和定长线缆采用几何模型。

```bash
cd /home/ruiw/projects/ruiw/dynamic_plug_insertion
env -u PYTHONPATH -u LD_LIBRARY_PATH -u MUJOCO_GL PYTHONNOUSERSITE=1 \
  .venv/bin/python -m tasks.dual_arm_safety --viewer --camera loop
```

可用 `--video` 在无界面环境录制，或用 `--audit` 逐物理步检查关节限位和碰撞。工位尺寸、产线速度和碰触保持时间在 `workcells/washer_line/dual_arm_safety.yaml`。流程、日志和验证边界见 [双臂安规工位](docs/DUAL_ARM_SAFETY.md)。
