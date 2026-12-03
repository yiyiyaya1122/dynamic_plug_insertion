# 工位机械臂模型

每种机械臂占一个独立目录。模型描述、可视网格、坐标约定及其来源放在同一目录，工位网页从对应机型的回放读取连杆变换。

- `flexiv_rizon4/` 收录 Rizon4 的 MJCF、网格和上游许可。
- `dobot_pulsa7/` 收录由原厂 STEP 导出的六轴 URDF、网格、转换工具和关节预览。
- `aubo_is7(FT)/` 收录遨博 iS7(FT) 的官方 URDF、DAE 外观网格、STL 碰撞网格和工位回放工具。

新增机型时提供本机型的运动学和网格，用其逆解生成工位回放，在工位机械臂选择器中注册回放目录。

独立预览统一使用 robot_web/models/。修改模型后运行 python3 robot_models/build_preview.py robot_web 更新清单。
