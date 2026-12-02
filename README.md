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
