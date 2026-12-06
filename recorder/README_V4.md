# PiPER H Recorder V4（试采集版）
基于队友提供的分段采集源码（原版保留在 reference/），沿用 pyAgxArm 与人工示教。不是 Ubuntu piper_sdk 的替代品。

## 离线
`python -m unittest -v test_offline`（CSV 测试依赖已有 OpenCV）。`python record_v4.py --help`。

## 到实验室之后
优先使用队友已配置 pyAgxArm/agx_cando 的 Windows 环境，不要在当前 Ubuntu 盲目安装。先由设备负责人确认人工示教操作及停止方式，并核实原始角度与控制坐标、夹爪宽度、SDK/硬件限位。未核实前仅做离线测试。
在已配置的 Python 环境运行 `python record_v4.py --list-cameras`，确认腕部 RGB 编号 N；`python record_v4.py --camera-index N --check-only` 检查相机和 SDK 导入（不连接机械臂）。现场验证完成后才运行 `python record_v4.py --camera-index N`。S 开始，终端输入 red 或 blue，保持 observe 阶段至少 3 帧；4 接近与抓取，5 移动与释放，6 撤回，E 成功，F 失败，Q 退出。每阶段至少 3 帧，按顺序，不回跳。先红蓝各一条，通过后再各补四条。不要强行将关节拖至限位或为通过检查修改零位。

## 数据
默认独立目录 pi05_demos_v4。frames.csv 是通过在线筛选的原始 SDK 样本，不是全部原始 CAN 帧；拒绝样本的角度、原因和阶段留在 events.jsonl。已接收图像保存于 rgb/。成功或失败均不自动删除。episode.json 保存候选质量报告。候选通过才生成 frames_aligned.csv，动作跨度 50ms，末尾无法插值的标签为空；原始 CSV 保留。仅派生表内将 [-1,0) mm 小负夹爪值归零，0–70mm 为暂定数据范围，不是实测机械限位。严格数据筛选采用此前部署 SDK 与硬件限位的近似交集，非安全认证。记录实际相机帧率不固定，训练时仍需独立 20Hz 重采样和末尾动作 mask；不能直接把派生 CSV 当作训练就绪数据。

## 限制
尚未验证真实硬件、双 SDK 坐标、夹爪独立时间戳及绝对反馈年龄；时间戳推进与图像/状态软件读取间隔不是硬件同步。未集成 Ubuntu 上位机，不修改旧数据、旧权重或控制限位。保留原始队友 SDK 连接和人工示教流程，未实测 SDK 初始化内部行为。
