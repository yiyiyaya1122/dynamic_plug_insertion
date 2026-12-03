# Robot Workspace Analyzer — 第二阶段增量开发需求

## 一、任务说明

当前 Robot Workspace Analyzer 项目已经按照之前的需求进行了初步开发。

请基于当前仓库进行增量开发，不要重新创建项目，不要无条件重构或覆盖已有可用代码。

本次主要目标：

1. 将环境管理方式从 pixi 迁移至 Conda。
2. 正式支持三款指定机械臂。
3. 完善机器人模型管理及验证机制。
4. 实现多机械臂工作空间统一对比。
5. 提高方向速度分析、动态任务可行性分析和基座安装优化的开发优先级。
6. 保留未来接入其他机械臂及 Algorithm Benchmark 的扩展能力。

---

## 二、检查当前项目状态

在修改代码之前，请先检查：

- 当前项目目录结构。
- Git 状态及已有代码。
- README.md。
- IMPLEMENTATION_PLAN.md。
- ARCHITECTURE.md。
- 已实现的 RobotModel、RobotRegistry。
- 已实现的工作空间分析算法。
- 已实现的可视化功能。
- 已有机器人模型资源。
- 当前环境配置及依赖。
- 已有单元测试及测试结果。

将现有功能划分为：

- Completed：已经实现且验证通过。
- Partial：部分实现。
- Missing：尚未实现。
- Blocked：受外部资源或依赖限制。

优先复用已经完成的模块，不要重复开发。

根据实际检查结果更新 IMPLEMENTATION_PLAN.md。

---

## 三、环境管理迁移至 Conda

不再使用 pixi，统一使用 Conda 管理项目环境。

### 3.1 环境要求

- Python 3.11。
- 使用 conda-forge。
- 使用 environment.yml。
- Pinocchio、Coal 等涉及 C/C++ 底层依赖的库优先通过 Conda 安装。
- 其他不方便通过 Conda 安装的库可以通过 pip 安装。
- 避免 Conda、pip 和系统 apt 重复安装同一底层依赖。
- 不强制依赖 ROS 2、CUDA 或 GPU。
- MuJoCo 作为可选仿真验证模块。

建议初始配置：

```yaml
name: robot_workspace_analyzer

channels:
  - conda-forge
  - nodefaults

dependencies:
  - python=3.11
  - pip
  - numpy
  - scipy
  - pinocchio
  - osqp
  - pyyaml
  - pydantic
  - h5py
  - pandas
  - matplotlib
  - plotly
  - typer
  - rich
  - pytest
  - pytest-cov
  - ruff

  - pip:
      - viser
```

以上仅作为参考，根据当前项目实际使用的依赖进行调整。

### 3.2 迁移要求

- 检查原有 pixi.toml、pixi.lock 和 pyproject.toml。
- 保留已有项目构建及打包配置。
- 将实际需要的运行时依赖和开发依赖迁移到 Conda。
- 更新所有安装、运行和测试文档。
- 确认 Conda 环境运行正常之后，再清理不需要的 pixi 配置。
- 不要修改系统 Python 环境。
- 如果已经存在同名 Conda 环境，不要直接删除，应先检查环境状态。
- 实际验证 Pinocchio、碰撞检测库和 Viser 的导入及基础功能。

最终支持：

```bash
conda env create -f environment.yml
conda activate robot_workspace_analyzer

pip install -e . --no-deps

pytest
```

请实际执行环境验证和项目测试。若当前执行环境不允许安装 Conda 或相关依赖，明确记录阻塞原因。

---

## 四、正式支持三款机械臂

当前项目明确要求支持：

| Robot ID | 厂商 | 型号 | 预期自由度 |
|---|---|---|---|
| flexiv_rizon4 | Flexiv | Rizon 4 | 7 |
| dobot_pulsa7 | DOBOT | PULSA 7 | 6 |
| aubo_is7(FT) | AUBO | iS7(FT) | 6 |

三款机械臂都是正式开发目标，不是可选功能。

实际自由度必须根据机器人模型及厂商资料进行验证。

### 4.1 通用架构要求

所有机械臂必须共享同一套：

- RobotModel。
- RobotRegistry。
- RobotSpec。
- FK / IK。
- Jacobian。
- Workspace Sampling。
- Collision Analysis。
- Manipulability Analysis。
- Directional Velocity Analysis。
- Task Feasibility Analysis。
- Base Placement Optimization。

禁止针对不同机械臂重复实现核心工作空间分析算法。

禁止写死：

- 机器人自由度。
- 关节数量。
- 关节名称。
- 关节排列顺序。
- Base Frame。
- Flange Frame。
- TCP Frame。
- 关节运动限制。
- 机械臂尺寸。

注意正确处理 Pinocchio 的 nq 和 nv，以及连续关节、固定关节和活动关节之间的区别。

---

## 五、机器人模型资源管理

### 5.1 Flexiv Rizon 4

优先参考：

- https://github.com/flexivrobotics/flexiv_description
- https://github.com/google-deepmind/mujoco_menagerie/tree/main/flexiv_rizon4
- https://www.flexiv.cn/software/rdk/manual/robot_description.html

优先使用准确的官方 URDF 和 Mesh。

注意区分 Rizon 4、Rizon 4s 和其他硬件版本。

### 5.2 DOBOT PULSA 7

参考：

- https://www.dobot.cn/products/pulsa/pulsa.html
- https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4
- https://robodk.com/robot/Dobot/Pulsa-7

目前尚未确认公开可用的准确官方 URDF。

请进一步检查官方资源及当前仓库中是否已经存在用户提供的模型。

如果缺少准确模型：

- 创建 RobotSpec。
- 创建模型资源目录。
- 标记 missing_assets。
- 提供后续模型导入能力。
- 输出具体缺失资料清单。
- 继续开发其他机器人相关功能。

禁止使用 CR7、CR7A 或其他型号冒充 PULSA 7。

### 5.3 AUBO iS7

参考：

- https://github.com/AuboRobot/aubo_description
- https://github.com/AuboRobot/aubo_ros_driver
- https://developer.aubo-robotics.cn/hardware/robot_arm_is.html

检查准确型号对应的 URDF、SRDF、Mesh 和机器人参数是否存在。

注意区分 AUBO i7、iS7、iS7(FT)、iS7 SE 及不同硬件版本。

禁止使用其他型号冒充 AUBO iS7。

### 5.4 资源管理结构

根据现有项目结构合理调整，建议：

```text
assets/
└── robots/
    ├── flexiv_rizon4/
    │   ├── original/
    │   ├── derived/
    │   ├── meshes/
    │   ├── specification.yaml
    │   ├── sources.yaml
    │   └── README.md
    │
    ├── dobot_pulsa7/
    │   ├── original/
    │   ├── derived/
    │   ├── meshes/
    │   ├── specification.yaml
    │   ├── sources.yaml
    │   └── README.md
    │
    └── aubo_is7(FT)/
        ├── original/
        ├── derived/
        ├── meshes/
        ├── specification.yaml
        ├── sources.yaml
        └── README.md

configs/
└── robots/
    ├── flexiv_rizon4.yaml
    ├── dobot_pulsa7.yaml
    └── aubo_is7(FT).yaml
```

原始模型和派生模型应分开管理。

如需进行以下操作，应生成派生模型：

- package:// 路径解析。
- Xacro 转换。
- Mesh 路径修正。
- TCP 添加。
- 碰撞模型简化。
- 固定关节处理。

保留修改记录、模型来源、版本、许可证和文件哈希。

---

## 六、Robot Model Manager

完善机器人模型管理器，使未来增加第四款、第五款机械臂时，原则上只需导入模型资源和配置，不需要修改核心分析算法。

### 6.1 RobotSpec

统一配置 Schema，至少包含：

```yaml
schema_version: 1

robot:
  id: dobot_pulsa7
  manufacturer: DOBOT
  model_name: PULSA 7
  expected_dof: 6
  hardware_revision: null

  model:
    urdf: null
    srdf: null
    mjcf: null

  frames:
    base: null
    flange: null

  joints:
    active_joint_names: null

  limits:
    position: null
    velocity: null
    acceleration: null
    jerk: null
    torque: null

  payload:
    rated_mass_kg: null

  capabilities:
    kinematics: false
    collision: false
    dynamics: false

  metadata:
    source: null
    license: null
    model_status: missing_assets
```

上述配置是缺失模型时的结构示例，不是真实机器人参数。

### 6.2 参数来源管理

每项参数应记录来源：

- official_urdf
- official_datasheet
- official_sdk
- vendor_provided
- simulation_model
- measured
- estimated
- unknown

必须区分：

- 官方规格参数。
- 仿真模型参数。
- 理论计算参数。
- 实测参数。
- 人工假设参数。

对于缺失参数，返回 unavailable 或 N/A，并附带原因。

不要虚构关节速度、加速度、力矩、惯量、连杆长度及负载限制。

### 6.3 机器人导入

提供通用机器人模型导入能力，例如：

```bash
rwa robot import \
    --id new_robot \
    --urdf /path/to/robot.urdf \
    --mesh-dir /path/to/meshes
```

需要支持：

- 导入 URDF。
- 解析或配置 Mesh 搜索路径。
- 识别活动关节。
- 识别机器人自由度。
- 提取已有的关节限制。
- 配置 Base 和 Flange。
- 配置 TCP。
- 生成 RobotSpec。
- 验证模型。
- 注册到 RobotRegistry。

对于无法自动确定的 Base、Flange 和 TCP，应要求显式配置，而不是任意猜测。

---

## 七、Robot Model Validator

实现或完善模型验证工具。

支持：

```bash
rwa robot list

rwa robot inspect --robot flexiv_rizon4

rwa robot validate --robot flexiv_rizon4

rwa robot validate --robot dobot_pulsa7

rwa robot validate --robot "aubo_is7(FT)"

rwa robot validate --all
```

验证内容：

1. URDF 文件存在性。
2. URDF 语法及结构。
3. Mesh 路径有效性。
4. 活动关节数量。
5. 预期自由度一致性。
6. 关节名称及顺序。
7. Base 和 Flange Frame。
8. 关节位置限制。
9. 关节速度限制。
10. 动力学参数。
11. 碰撞模型。
12. FK / IK 一致性。
13. Jacobian 数值差分验证。
14. 模型来源及许可证。

分别判断以下能力是否可用：

- Kinematics Ready。
- Collision Ready。
- Velocity Analysis Ready。
- Acceleration Analysis Ready。
- Dynamics Ready。
- Visualization Ready。

模型验证状态不能仅由配置文件是否存在决定。

每款机械臂生成独立的验证报告。

---

## 八、统一末端工具和 TCP

不同机械臂应使用相同的任务工具进行对比。

将末端工具与机器人本体模型解耦。

支持：

- 夹爪。
- 六维力传感器。
- 插头。
- 腕部相机。
- 法兰转接件。
- 上述设备的组合模型。

定义统一 ToolSpec：

```yaml
tool:
  id: plug_gripper

  flange_to_tcp:
    xyz_m: [0.0, 0.0, 0.0]
    quaternion_xyzw: [0.0, 0.0, 0.0, 1.0]

  mass_kg: null
  center_of_mass_m: null
  inertia_kg_m2: null

  collision_model: null
```

不同机器人可以通过独立 Flange Adapter 安装同一个 ToolSpec。

分析时必须区分：

- Flange Workspace。
- TCP Workspace。
- Plug Tip Workspace。

动态插入任务优先使用实际插头的任务参考坐标系进行分析。

---

## 九、多机械臂工作空间对比

实现三款机械臂的统一工作空间比较：

```bash
rwa compare \
    --robots flexiv_rizon4 dobot_pulsa7 "aubo_is7(FT)" \
    --task configs/tasks/dynamic_insertion.yaml
```

至少支持：

### 9.1 几何工作空间

- FK Sampling。
- Reachability Point Cloud。
- Voxel Workspace。
- 工作空间体积估计。
- XY / XZ / YZ 切片。
- 多机械臂工作空间叠加。
- 工作空间交集与差集。

### 9.2 姿态工作空间

- Orientation Capability Map。
- 指定插入姿态可达性。
- 任务姿态覆盖率。
- 可行 IK 解数量或采样统计。
- 自碰撞及环境碰撞过滤。

### 9.3 运动能力

- Manipulability。
- Jacobian Singular Values。
- Jacobian Condition Number。
- Joint Limit Margin。
- Directional Velocity Capability。
- Combined Motion Capability。

### 9.4 动态任务能力

- 连续 IK。
- 轨迹可行性。
- 有效插入区域。
- 可用作业时间。
- 最大理论可行产线速度。
- 关节速度及力矩瓶颈。
- 基座安装位置。

所有对比应统一：

- 世界坐标系。
- 任务坐标系。
- 工具配置。
- 体素大小。
- 采样规则。
- 指标定义。
- 归一化规则。
- IK 搜索预算。
- 碰撞检查条件。

需要明确区分未测试、未找到可行解和已验证不可行。

---

## 十、提高方向速度能力分析的优先级

Directional Velocity Analysis 是本次增量开发的重要功能。

不要仅仅比较机械臂厂商给出的最大 TCP 速度。

需要分析机器人在特定插入姿态和关节位形下的速度能力。

### 10.1 指定方向最大速度

使用线性规划求解：

```text
maximize alpha

subject to:

J_v(q) @ dq = alpha * direction
J_w(q) @ dq = 0

-dq_max <= dq <= dq_max

alpha >= 0
```

要求支持：

- 沿世界 X、Y、Z 方向。
- 沿产线运动方向。
- 沿插入轴方向。
- 任意自定义方向。
- 保持末端姿态不变。
- 冗余自由度速度优化。

输出：

- 最大瞬时理论末端速度。
- 对应关节速度。
- 关节速度利用率。
- 限制运动能力的关节。
- 求解状态。
- 约束残差。

### 10.2 组合运动能力

动态插入任务同时存在：

```text
v_tcp =
    conveyor_velocity * conveyor_direction
    + insertion_velocity * insertion_direction
```

判断是否存在满足关节速度限制的 dq：

```text
J(q) @ dq = desired_twist
```

不能分别计算两个方向的最大速度后直接相加。

生成：

- 产线速度 × 插入速度可行性地图。
- 沿产线位置的最大跟踪速度曲线。
- 不同机器人方向速度能力对比。
- 关节速度瓶颈曲线。

缺少真实关节速度限制时，对应功能返回 unavailable。

注意计算结果属于瞬时理论能力，不代表真实机器人能够持续以该速度运行。

---

## 十一、动态插入任务可行性分析

当前应用场景：

- 机械臂已经抓住插头。
- 插座沿直线产线持续运动。
- 机械臂完成动态接近、同步跟踪、精确对准、插入、释放和退出。
- 产线真实布局尚未最终确定。

因此场景参数必须可配置。

TaskSpec 示例：

```yaml
task:
  id: dynamic_insertion

  conveyor:
    origin_xyz_m: [0.4, 0.3, 0.8]
    direction: [1.0, 0.0, 0.0]
    length_m: 1.2
    velocity_mps: 0.1
    motion_profile: constant

  socket:
    orientation_xyzw: [0.0, 0.0, 0.0, 1.0]
    insertion_axis_local: [0.0, 0.0, 1.0]

  insertion:
    approach_distance_m: 0.05
    depth_m: 0.02
    insertion_velocity_mps: 0.02
    position_tolerance_m: 0.001
    orientation_tolerance_deg: 2.0

  constraints:
    check_self_collision: true
    check_environment_collision: true
    maximum_joint_velocity_ratio: 0.8
    minimum_joint_margin_ratio: 0.05
```

以上参数仅用于仿真示例，不是真实产线规格。

### 11.1 连续轨迹分析

实现：

- 插座运动轨迹生成。
- 各阶段 TCP 参考轨迹生成。
- 连续 IK。
- 多初值 IK。
- 关节轨迹连续性检查。
- 关节速度检查。
- 关节加速度检查（数据可用时）。
- 奇异性检查。
- 碰撞及插值碰撞检查。
- 失败原因定位。

使用前一时刻关节解作为下一时刻 IK 初值。

不得仅根据离散位置分别存在 IK 解，就判断整条动态插入轨迹可行。

### 11.2 Dynamic Insertion Window

输出：

- 几何可达区。
- 指定姿态可达区。
- 无碰撞区。
- 满足速度约束的区域。
- 连续轨迹可行区。
- 可行任务启动位置。
- 最晚任务启动位置。
- 有效作业区间。
- 可用作业时间。
- 任务结束位置。
- 剩余作业时间。
- 理论最大可行产线速度。
- 不可行原因。

需要区分：

1. 单个位姿可达区间。
2. 持续保持预插入姿态的可行区间。
3. 完成完整插入、释放和退出任务的可行启动区间。

不能将这三种区间混为一谈。

匀速情况下可以通过距离与速度计算时间窗口；变速情况下需要根据目标运动轨迹计算实际时间。

---

## 十二、基座安装位置优化

提高 Base Placement Optimization 的开发优先级。

需要支持三款机械臂在相同动态插入任务下的安装位置优化。

第一版优化变量：

```text
base_pose = [x, y, z, yaw]
```

根据安装方式允许后续扩展 roll、pitch。

支持：

- 安装位置范围。
- 安装高度范围。
- 安装方向范围。
- 固定安装平面。
- 基座与环境碰撞约束。
- 候选基座网格采样。
- 粗搜索。
- 局部细化搜索。
- Top-K 候选位置。

优化目标：

1. 最大化连续有效动态插入区域。
2. 最大化可用作业时间。
3. 最大化方向速度裕量。
4. 最大化最小可操作度。
5. 最大化最小关节限位余量。
6. 最大化非预期碰撞距离。
7. 最小化关节速度利用率。
8. 最小化关节运动量。

先过滤不满足硬约束的候选位置，再进行多目标排序或 Pareto 分析。

不要使用综合评分掩盖碰撞、超限、不可达或数据缺失。

需要生成：

- XY 安装位置热力图。
- 不同安装高度的热力图。
- 不同安装方向的热力图。
- 推荐安装位置。
- 对应有效插入区域。
- 对应速度能力。
- 对应关节轨迹。
- 三款机器人最优安装方案对比。

---

## 十三、完善 Viser 可视化界面

基于现有可视化代码进行扩展，不要重新开发整个 GUI。

建议增加以下功能页面或功能组：

### Robot Manager

- 三款机器人选择。
- 模型状态。
- 自由度。
- 机器人参数。
- 模型缺失原因。
- 模型验证结果。
- 导入新机器人。

### Workspace Viewer

- 机器人三维模型。
- 关节角度滑块。
- TCP / Flange / Plug 坐标系。
- 可达点云。
- 体素地图。
- 多机器人工作空间叠加。
- 工作空间交集及差集。
- XY / XZ / YZ 切片。

### Capability Viewer

- 姿态能力地图。
- 可操作度地图。
- 最小奇异值地图。
- 关节限位余量地图。
- 方向速度能力地图。
- 碰撞风险地图。

### Task Analyzer

- 产线位置及方向调整。
- 产线速度调整。
- 插入方向及姿态调整。
- 插入深度配置。
- 动态目标轨迹显示。
- 有效插入区域显示。
- 连续关节轨迹回放。
- 不可行原因显示。

### Base Optimizer

- 基座安装位置调整。
- 安装位置热力图。
- Top-K 候选位置。
- 推荐安装位置。
- 各候选位置任务分析结果。

### Robot Comparison

- 三款机器人同时显示。
- 相同场景下的任务可行性对比。
- 相同色标下的能力地图。
- 最大方向速度曲线。
- 有效动态插入窗口对比。
- 各项指标表格。

要求：

- 耗时计算与 GUI 解耦。
- 支持计算进度显示。
- 支持分析任务取消。
- 支持中间结果缓存。
- 支持结果保存与重新加载。
- 不允许用人工生成的示例数据冒充真实机器人分析结果。

---

## 十四、结果存储及 Benchmark 接口

保持原有结果格式兼容性。

为未来 Algorithm Benchmark 提供统一的 Robot Capability Report。

建议输出：

```text
results/
└── experiment_id/
    ├── metadata.json
    ├── resolved_config.yaml
    ├── model_validation.json
    ├── robot_capability.json
    ├── reachable_workspace.h5
    ├── orientation_map.h5
    ├── manipulability_map.h5
    ├── velocity_map.h5
    ├── trajectory.npz
    ├── trajectory_feasibility.json
    ├── insertion_window.json
    ├── recommended_base_poses.json
    ├── comparison.csv
    ├── figures/
    └── report.html
```

支持区分：

- theoretical
- simulated
- measured

所有结果记录：

- Robot ID。
- 模型版本。
- 文件哈希。
- 工具配置。
- 任务配置。
- 软件版本。
- Git Commit。
- 随机种子。
- 采样分辨率。
- 分析算法。
- 求解器配置。
- 缺失参数。
- 分析状态。

当前不需要实现完整 Algorithm Benchmark，但输出应能够被未来 Benchmark 直接读取。

---

## 十五、本次开发优先级

不要一次性完成所有高级功能。根据当前仓库状态按以下优先级增量实现。

### P0：环境迁移及多机械臂基础支持

- Conda 环境。
- 三款 RobotSpec。
- Robot Registry。
- Robot Model Manager。
- Robot Model Validator。
- 准确机器人模型资源接入。
- FK / IK / Jacobian 通用性验证。
- 基础工作空间分析。
- 三款机器人切换及对比。
- 已有功能回归测试。

### P1：任务级工作空间分析

- 指定插入姿态可达性。
- Manipulability Map。
- Joint Limit Margin。
- 自碰撞及环境碰撞。
- Directional Velocity Analysis。
- Combined Motion Capability。
- 连续 IK。
- 动态插入作业窗口。

### P2：硬件选型及工位优化

- Base Placement Optimization。
- 多机械臂任务能力对比。
- 速度能力热力图。
- 安装位置热力图。
- 自动分析报告。
- Viser 高级交互功能。

### P3：后续扩展

- 多分支 IK 搜索。
- 精细动力学能力分析。
- MuJoCo 轨迹执行验证。
- 真机实测数据导入。
- 实际控制器性能校正。
- Algorithm Benchmark 集成。

如果 P0 中的功能已经完成并通过验证，不要重复实现，直接推进 P1。

---

## 十六、测试与验收标准

至少增加以下测试：

- 多机械臂模型加载测试。
- 六自由度与七自由度兼容性测试。
- 缺失模型处理测试。
- 缺失关节速度参数处理测试。
- FK / IK 一致性测试。
- Jacobian 数值差分测试。
- TCP 偏移测试。
- 机器人基座位姿变换测试。
- 工作空间采样可复现性测试。
- 工作空间体素索引测试。
- 方向速度线性规划测试。
- 组合速度可行性测试。
- 连续 IK 测试。
- 动态插入窗口测试。
- 多机械臂结果比较测试。
- 已有功能回归测试。

对于涉及数学正确性的算法，应使用简单且具有解析解的机器人模型进行交叉验证。

仅仅程序能够运行，不代表算法正确。

---

## 十七、执行及交付要求

请直接基于当前仓库执行本次增量开发。

首先：

1. 检查现有代码和开发状态。
2. 更新 IMPLEMENTATION_PLAN.md。
3. 更新 ARCHITECTURE.md。
4. 建立或更新 ROBOT_ASSETS_STATUS.md。
5. 创建 Conda 环境配置。
6. 完成 P0 功能。
7. 根据实际完成情况推进 P1。
8. 实际运行单元测试和示例。
9. 修复发现的问题。
10. 更新 README。

最终输出开发报告，明确说明：

- 本次新增功能。
- 本次修改功能。
- 保留的已有功能。
- 三款机械臂各自的模型支持状态。
- 实际通过的测试。
- 未通过的测试。
- 缺失的模型及参数。
- 尚未验证的功能。
- 下一阶段开发建议。

不要只给出实施建议或伪代码，应实际修改项目并完成可运行的功能。

禁止虚构模型参数、测试结果或未实现功能。

本次不需要开发 PID、MPC、强化学习、VLA 或完整 Algorithm Benchmark。

最终设计目标仍然是：

**一个能够持续扩展不同机械臂、不同工具、不同场景及不同机器人操作任务的 Robot Capability & Task Feasibility Analyzer。**