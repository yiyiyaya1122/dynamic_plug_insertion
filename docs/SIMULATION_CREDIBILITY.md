# 动态插入仿真可信度

## 审计与实现

以 `f434f9510969227caae96666c3b4faee2a771220` 为基线。原 MuJoCo 任务已有 CN3 接触几何、编码器与腕部视觉入口、四阶段插入、变速与急停回归。该版本把逐脚实际深度、实际槽孔配合和接触真值送入同一个在线判定器。相机先算出未来送达时刻的估计，又在后续控制轮次按采集时间叠加预测。站点六维传感器当时只记录。

- `state_machine.py` 由相机或编码器目标、机器人反馈、仿真夹爪反馈、力觉、产线观测和名义几何驱动。在线与离线共用成功阈值的定义，实际逐脚几何只进入 `evaluator.py`。`metrics.json` 记录 `online_outcome`、`evaluation`、两者混淆类别，以及依据实际几何和撤离结果计算的兼容字段 `outcome`。原 `TrialJudge` 保留给归档数据。
- `simulation/scheduling/` 以仿真时间调度。在采集时绑定图像和机器人反馈，实际到达后才拟合。乱序和重复帧按序号丢弃。控制时刻仅从最后一次拟合的时间原点外推，分别记录最后有效测量、最近送达图像和估计时刻。多个采样周期独立可配置，保持旧场景频率。如果物理步长无法整除某采样周期，实际采样取到期后的首个物理步。
- `simulation/sensors/` 从 MuJoCo Site 读取六维 Wrench。原始 Site 量表示父 link 对子树的作用，闭环前按相反符号变换为外载荷。补偿模式按模型质量与质心或显式标定参数扣除重力和固定零偏；可配置附加漂移、噪声、限幅、延迟和低通。运行记录保留原始、补偿、滤波、世界系 TCP 参考点和独立接触真值。法兰 Site 的模拟标定参数会随运行保存。
- 过期视觉不会制造替代目标。接触前停止接近，观测恢复后重新同步。接触后禁用轴向推进并请求仿真产线制动。制动期间仅使用独立载具反馈做速度同步，在确认停止后撤离。支持力觉失效、急停、孔沿卡滞和配置的力及力矩上限。普通指令延迟独立于紧急抑制。

## 复现

运行于 `flexiv3-infer` 的 `dynamic_plug_insertion` 环境。新机器可使用 `conda env create -f environment.yml`；网页回放测试需要 `node` 与已有的历史验收夹具。

```bash
cd /home/midea/projects/anyplug-AI/dynamic_plug_insertion
sim() {
  env -u PYTHONPATH -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 \
    /home/midea/miniconda3/envs/dynamic_plug_insertion/bin/python "$@"
}
PATH=/home/midea/.local/node/bin:$PATH sim -m pytest -q
sim -m benchmarks.dynamic_insertion.accept
sim -m benchmarks.dynamic_insertion.conveyor_profiles
sim -m tasks.dynamic_insertion --demo moving --force-sensor-mode compensated_ft_sensor
```

可将下面的配置加到以 `moving_insert.yaml` 为基础的新场景。速度、阈值和延迟均为示例仿真假设。

```yaml
physics_period_s: 0.001
control_period_s: 0.005
timing:
  robot_state_period_s: 0.002
  encoder_period_s: 0.002
  force_sensor_period_s: 0.002
  state_machine_period_s: 0.020
  command_delay_s: 0.002
force_sensor:
  mode: compensated_ft_sensor
  delay_s: 0.003
  low_pass_hz: 30
safety:
  max_force_n: 25
  max_torque_nm: 6
observation_source: vision_shadow
vision:
  delivery_delay_s: 0.1
  delivery_jitter_std_s: 0.005
  drop_probability: 0.02
  faults:
    - {kind: occlude, start_s: 2.0, duration_s: 0.2}
```

视觉故障类型可用 `occlude`、`depth_invalid`、`drop`、`duplicate`。视觉预计送达的物理步才可使用数据。默认估计器预测上限可能短于配置的延迟，超限会报告为不可用。

## 验证结果

环境和模型相同，基线及候选版均在 `flexiv3-infer` 执行。基线是 55 项测试通过，候选版是 62 项测试通过。两者各有 17 项子测试通过。历史网页回放使用机器上已有的 Node.js；默认 SSH PATH 未包含该安装。

下列是种子 7 的单次结果。位置 RMSE 沿产线轴测量。深度是三脚物理评分的峰值有效插入深度。轴向力是接触真值，用于比较相同物理指标。

| 工况 | 版本或力觉模式 | 结果 | 跟随 RMSE (mm) | 峰值有效深度 (mm) | 峰值轴向力 (N) |
| --- | --- | --- | ---: | ---: | ---: |
| 纯跟随 | 基线 / M1 理想接触对照 | 跟随结束 | 0.118 / 0.118 | 0 / 0 | 0 / 0 |
| 静态插入 | 基线 / M1 理想接触对照 | 均插入、撤离、复位 | 0.12 / 0.12 | 12.53 / 12.53 | 15.09 / 15.09 |
| 移动插入 | 基线 / M1 理想接触对照 | 均插入、撤离、复位 | 0.19 / 0.19 | 12.53 / 12.53 | 15.01 / 15.03 |
| 孔沿顶住 | 基线 / M1 理想接触对照 | 均识别顶住并撤离 | 0.26 / 0.26 | 0 / 0 | 14.02 / 14.02 |
| 移动插入 | M1 原始 Site 六维力 | 插入深度未达到 | 0.110 | 0 | 0 |
| 移动插入 | M1 补偿 Site 六维力 | 在线与几何评分均通过 | 0.209 | 12.530 | 14.984 |

补偿模式另完成静态插入，孔沿工况仍失败并撤离。未补偿模式也试了静态插入和孔沿工况，二者均停止在孔沿。两种姿态的静止 Site 力与重力负载符号相反，补偿后的静止初始力残差通过 0.05 N 测试。移动插入的一组超力试验将观测力阈值设为 5 N，在 3.010 s 触发停机，随后轴向正向命令为 0 并完成撤离。同次过程的物理峰值为 14.98 N，阈值是指令控制触发，实际瞬时接触仍由仿真物理决定。

`benchmarks.dynamic_insertion.accept` 验证两类场景的跟随、正常移动插入及孔沿失败，六组结果通过已有验收。产线基准的五组变速、停线恢复、同步阶段急停、接近阶段急停和接触后急停通过。测试验证 1.0 s 采集的相机数据在 1.099 s 不可用，最早到 1.1 s 才进入估计器。

## 验证边界与后续顺序

- **M1** 实现在线判定分离、独立采样与延迟闭环、三种力觉输入和一批异常处理。继续补动态惯性补偿、六维 Wrench 到任意 Socket Frame 的闭环接口、编码器与机器人状态异常注入、关节限位与奇异点诊断、覆盖各阶段的故障矩阵。真实硬件的六维力传感器、夹爪反馈、PLC 互锁和协调停机都需要单独验证。
- **M2** 先用相同带延迟观测比较滑窗、Alpha-Beta 与多种 Kalman，再增加三维和六维插座观测、移动参考系、PBVS、六维导纳、混合力位与受约束差分 IK。接触阶段仍用原平移速度导纳。
- **M3** 先引入带来源标记的上下层线体及物理支架，再推进分级碰撞和独立插头刚体。当前留置属于 `kinematic_retention`，真实抗拉力和释放可靠性需要实验。测量支架刚度、线缆张力和保持力后才能校准敏感性范围。
- **M4** 等传感器和接触模型稳定后建设配对 Monte Carlo、分阶段评价、报告及 ROS 2 只读 Shadow Node。当前 ROS 2 入口仍是原型，工厂整循环节拍没有完成验证。动态抓线沿用现有范围。
