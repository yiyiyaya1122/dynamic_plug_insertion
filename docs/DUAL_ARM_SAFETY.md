# 双臂安规工位

R1 使用 Flexiv Rizon 4，R2 使用 CAD 派生的 Dobot PULSA 7，安装在输送线同侧。两只测试插座各有一条电动直线轴，洗衣机也通过直线轴运动。抓线完成后，夹有插头的测试座与洗衣机沿同一参考轨迹到达 R2，空座反向返回 R1。两轮任务交换测试座角色。

到达 R2 后，洗衣机与测试座停车。R2 的探针需要在金属触点上保持实际 MuJoCo 接触。安规结果由仿真配置输入，通过后 R2 拔出测试插头，等待有空闲插座进入上方接插窗口。上方多个插座持续运行，任务在接插时才选择一只插座。选中后 R2 连续更新跟随目标，洗衣机复行。实际 TCP 达到深度、径向误差和姿态门限后，夹爪松开，插头随选中的插座运动。安规失败时，插头留在测试座。

## 运行

```bash
cd /home/ruiw/projects/ruiw/dynamic_plug_insertion
sim() {
  env -u PYTHONPATH -u LD_LIBRARY_PATH PYTHONNOUSERSITE=1 \
    /home/ruiw/projects/ruiw/dynamic_plug_insertion_dual_arm/.venv/bin/python "$@"
}
sim -m tasks.dual_arm_safety --viewer
sim -m tasks.dual_arm_safety --viewer --camera loop
sim -m tasks.dual_arm_safety --cycles 2 --audit
sim -m tasks.dual_arm_safety --cycles 2 --video --camera cell
sim -m tasks.dual_arm_safety --cycles 2 --video --camera loop
sim -m tasks.dual_arm_safety --cycles 1 --test-result fail
sim -m pytest -q tests/test_dual_arm_safety.py
```

`--viewer` 使用桌面显示，运行完成后窗口可继续查看；`--camera cell`（默认）聚焦双臂安规工位特写，`--camera loop` 展示完整闭合环形流水线。无界面模式输出 `summary.json`、`events.json`、`trajectory.json` 和本次配置，`--video` 在有 ffmpeg 时额外保存标注 MP4，否则保存 12 fps 的 JPEG 帧。故意模拟安规失败时命令返回 1，并保留停机原因和插头所在测试座。

## 验证边界

- 机械臂用固定连杆、关节限位和位置执行器运动。流程用实际 TCP 反馈检查抓取及插入姿态，探针检测依据探头与金属触点的物理接触。安规电测结果是场景输入。
- 本场景的插头夹持、松爪后留置和线缆采用运动学模型。三脚三孔采用原有外形，接插判据采用实测 TCP 几何门限。物理柔顺插入可以用仓库原有 `tasks.dynamic_insertion` 单臂任务单独验证。
- 当前工位尺寸、PULSA 7 的驱动增益与惯量属于仿真假设。PULSA 7 沿用仓库 CAD 网格与关节模型。夹爪、探针安装尺寸和整线干涉结果仍需按实物校核。

## 全轨迹审计

`--audit` 在每个物理步检查两臂关节位置与当前模型限位，检查两臂之间、各臂非相邻连杆的自碰撞，以及连杆和末端与工装之间的几何距离。工装包括洗衣机及探针靶、输送线、固定支架、测试轨道和滑座、上方插座和测试仪。审计使用 MuJoCo 有符号包络距离，接近零的结果用 COAL 的原始三角网格或原尺寸基本体复核。正常探针尖端与当次金属触点的接触单独判定，探针杆和其他部件仍参与筛查。

`clearance_audit.json` 保存每阶段最小净距、关节余量和碰撞对。`joint_audit.npz` 保存逐步实际关节位置，顺序为 R1 七轴后接 R2 六轴。净距为 null 表示该阶段所有已检查对的净距至少达到 15 mm 的搜索上限。审计按模型几何和离散采样给出结果，保留了同一连杆、相邻关节的装配重合。接插件插脚与插孔的接触、夹爪运动学留置、线缆与工装干涉不由本审计判定。

## 混合双臂验收（环形产线 & 零穿模版）

场景基于工厂实景与 RWA 环形流水线结构升级：包含闭合体育场环形滚筒输送线（直线工作段 68 根不锈钢滚筒 + 两端圆弧回流段 + 9 台循环开盖滚筒洗衣机）、闭合环形上方供电插座导轨（44 只循环供电插座与外置 L 型龙门立柱）、双直线模组测试台（不锈钢台面、黑色拖链、红白快夹测试座）、蓝白安规综合测试仪、混凝土地面安全标线与黄顶工业安全围栏，以及双臂工业珠光漆外壳、黄色指爪电动夹爪和腕部 D405 相机。

使用默认配置完成两轮 50.34 s 仿真。2 ms 间隔共审计 25,171 帧（除双臂自身与臂-工装外，额外纳入 `shuttle_washer`、`shuttle_conveyor`、`table_conveyor`、`table_washer` 工装间防穿模对），全部 13 轴实测位置均在模型限位内，**0 碰撞 / 0 穿模**：

- 测试座/测试台 vs 洗衣机/输送线：全程最小净距 > 15.00 mm（彻底消除旧版测试座嵌入洗衣机舱门 91 mm 及导轨支腿穿模问题）。
- R1 抓线（`r1_pick`）期间：最小净距 > 15.00 mm（消除旧版腕部距顶盖 1.66 mm 擦边风险）；插接测试座最小净距 6.94 mm（`r1_gripper_jaw_-1` vs `shuttle_0_housing`），R1 自碰撞最小净距 6.78 mm。
- R2 探针检测期间：探针杆与金属触点最小非预期净距 5.76 mm；拔插测试座最小净距 5.55 mm，R2 自碰撞最小净距 12.59 mm。
- R2 同步跟随及插入上方动态插座期间：夹爪与上方插座外壳最小净距 7.21 mm（入座阶段 8.96 mm），双轮测试座与洗衣机同步峰值误差 1.45 mm，两轮均一次准确入座。
