# PiPER H × Pi0.5 V4

## V5 Linux 连续示教上位机

V5 的入口是 `deployment/studio_v5.sh`。在 Ubuntu 桌面终端进入 `deployment`，先运行 `./studio_v5.sh --demo`，可用模拟机械臂和两路模拟相机练习零位校验、连续录制和数据审查。现场使用 `./studio_v5.sh` 启动真机采集，自动回零需要现场核验后的专用配置。

- [V5 使用说明、安装步骤和裁剪原则](deployment/README_V5.md)
- [V5 功能测试指南与问题排查](deployment/V5_TEST_GUIDE.md)
- [ROS 2 控制器、MoveIt 2 与真机采集启动](ros2_ws/README.md)

仓库的 `ros2_ws/src` 已包含 AgileX 官方 PiPER H ROS 2 控制器、URDF 和 MoveIt 2 配置。Ubuntu 22.04 上安装 ROS 2 依赖并编译后，可以用 `ros2_ws/start_piper_moveit.sh` 启动真机控制器，再用 V5 上位机采集数据；采集结束后的回零请求由 MoveIt 规划器处理。

以下各节记录 V4 的训练、部署和历史数据质量。

> 面向真实机械臂的视觉语言动作模型训练与部署系统

![Version](https://img.shields.io/badge/Version-V4.0-blue)
![Python](https://img.shields.io/badge/Python-3.10-yellow)
![Model](https://img.shields.io/badge/Model-Pi0.5-green)
![Robot](https://img.shields.io/badge/Robot-PiPER_H-orange)
![Status](https://img.shields.io/badge/Status-Prototype-orange)

## 1. 项目简介

本项目面向松灵 PiPER H 六轴机械臂，基于 Pi0.5
视觉语言动作模型（Vision-Language-Action Model，VLA），
构建涵盖真实数据采集、数据质量检查、模型微调、
离线评估及机械臂部署的完整技术流程。

项目以腕部RGB摄像头作为主要视觉输入，
结合机械臂六轴关节状态、夹爪状态及任务指令，
实现面向红蓝物块抓取与放置任务的动作预测。

V4版本重点解决历史示教数据质量、
SDK反馈截断、观测状态一致性以及训练动作序列完整性问题，
为后续真实机械臂闭环部署建立基础。

当前版本为离线验证通过的试采集与部署诊断版本，
尚未完成真机自主抓取验收。

## 2. 系统架构

```mermaid
flowchart TD
    A[PiPER H真实机械臂] --> B[人工示教与图像采集]
    B --> C[数据质量检查]
    C --> D[20Hz时间重采样]
    D --> E[LeRobot数据集转换]
    E --> F[完整动作窗口筛选]
    F --> G[Pi0.5 LoRA微调]
    G --> H[独立验证集评估]
    H --> I[模型推理服务]
    I --> J[V4机械臂上位机]
    J --> K[原始反馈与动作诊断]
    K --> L[后续真机闭环验证]
```

## 3. V4核心功能

### 3.1 真实数据采集

- 支持PiPER H人工示教数据采集。
- 支持腕部RGB图像与六轴关节状态记录。
- 支持夹爪状态采集。
- 支持红色与蓝色物块任务。
- 支持分阶段任务记录。
- 保留原始记录与异常事件。
- 自动生成候选数据质量报告。

### 3.2 数据质量管理

- 关节角度范围检查。
- 非有限数值检查。
- 孤立异常尖峰检测。
- 采集时间间隔检查。
- 任务阶段完整性与顺序检查。
- 夹爪负值记录。
- 固定50ms动作标签生成。
- 不对缺失的末尾动作进行外推。

### 3.3 模型训练

- 基于官方Pi0.5 Base模型进行LoRA微调。
- 仅使用真实示教数据。
- 不加载旧仿真训练权重。
- 红蓝任务分层划分训练集与验证集。
- 独立计算V4数据归一化参数。
- 支持20步完整动作窗口筛选。
- 支持自动化数据转换及训练流程。

### 3.4 模型评估

- 单步与20步动作预测误差。
- 六轴关节MAE与RMSE。
- 夹爪宽度预测误差。
- 红蓝任务指令敏感性。
- 静止预测基线对照。
- 动作限位异常统计。
- 动作速度与加速度诊断。
- 推理延迟统计。

### 3.5 图形化上位机

- 六轴关节状态显示。
- 手动控制预览。
- 机械臂姿态保存与读取。
- 单摄像头与双摄像头界面。
- 原始CAN关节反馈读取。
- SDK反馈角度与原始角度对比。
- 分组反馈时效检查。
- Pi0.5模型推理接口。

V4诊断版保持真实运动锁定。
原始夹爪反馈、现场坐标一致性及模型推理入口
仍需进一步验证。

## 4. 硬件与软件环境

| 项目 | 配置 |
| --- | --- |
| 机械臂 | AgileX PiPER H |
| 自由度 | 6轴关节 + 夹爪 |
| 视觉输入 | 腕部RGB摄像头 |
| 原始图像 | 640 × 480 |
| 模型图像 | 256 × 256 |
| 通信方式 | CAN |
| 部署系统 | Ubuntu 22.04 |
| Python | 3.10 |
| 训练GPU | NVIDIA RTX 5090 |
| 基础模型 | Pi0.5 |
| 微调方式 | LoRA |
| 部署SDK | piper_sdk 0.6.2 |
| 采集SDK | pyAgxArm / agx_cando |

采集端和部署端使用不同SDK。
实际关节坐标及反馈定义需在正式采集前完成核查。

## 5. 数据与模型接口

| 参数 | 配置 |
| --- | --- |
| 训练采样频率 | 20Hz |
| 单步动作跨度 | 50ms |
| 预测动作步数 | 20 |
| 预测时间跨度 | 1s |
| 机械臂状态维度 | 7 |
| 机械臂动作维度 | 7 |
| 模型内部动作维度 | 32 |
| 关节单位 | rad |
| 夹爪单位 | m |
| 动作形式 | 下一时刻绝对状态 |
| 任务指令 | red / blue |

七维状态定义：

```text
[J1, J2, J3, J4, J5, J6, Gripper]
```

七维动作定义：

```text
[J1_next, J2_next, J3_next,
 J4_next, J5_next, J6_next, Gripper_next]
```

模型内部通过现有OpenPI数据变换机制适配动作维度。

## 6. 项目目录

```text
PiPER-H-Pi05-V4/
├── ros2_ws/
│   ├── src/                  # PiPER H ROS 2 控制器、URDF、MoveIt 配置
│   ├── build_piper_ros2.sh
│   └── start_piper_moveit.sh
├── recorder/
│   ├── record_v4.py
│   ├── quality.py
│   ├── pi05_demo_config.json
│   └── test_offline.py
├── training/
│   ├── convert_piper_real_v4.py
│   ├── install_v4_windows.py
│   ├── train_v4_pipeline.sh
│   ├── evaluate_piper_real_v4.py
│   └── test_*.py
└── deployment/
    ├── runtime/
    ├── configs/
    ├── studio.sh
    └── studio_v4.sh
```

## 7. 使用说明

### 7.1 数据采集端离线测试

```bash
cd recorder
python -m unittest -v test_offline
python record_v4.py --help
```

正式采集需使用已配置pyAgxArm和agx_cando的环境，
并由设备负责人确认人工示教及停止方式。

检查摄像头：

```bash
python record_v4.py --list-cameras
```

检查采集环境：

```bash
python record_v4.py --camera-index 1 --check-only
```

完成现场硬件与坐标验证后启动试采集：

```bash
python record_v4.py --camera-index 1
```

摄像头编号应根据实际设备调整。

| 按键 | 功能 |
| --- | --- |
| S | 开始录制并输入任务 |
| 4 | 接近物块并抓取 |
| 5 | 移动物块并释放 |
| 6 | 撤回机械臂 |
| E | 标记成功 |
| F | 标记失败 |
| Q | 退出程序 |

数据默认保存至独立的pi05_demos_v4目录。

### 7.2 数据转换与预检

```bash
cd training

python -m unittest -v test_converter

python convert_piper_real_v4.py \
    --source /path/to/pi05_demos_v4 \
    --report conversion_report_v4.json
```

默认仅进行数据质量预检，不启动模型训练。

正式数据转换需要真实的现场验证记录。

### 7.3 训练端

训练环境依赖已适配的OpenPI与LeRobot工程。

训练配置名称：

```text
pi05_piper_real_v4
```

训练数据集：

```text
zhiku/piper_real_red_blue_v4
```

验证数据集：

```text
zhiku/piper_real_red_blue_val_v4
```

训练脚本支持以下模式：

| 模式 | 功能 |
| --- | --- |
| check | 环境检查 |
| audit | 数据质量预检 |
| convert | 数据集转换 |
| norm | 归一化参数计算 |
| train | 显式授权后启动训练 |

在完成服务器路径配置、V4训练配置和窗口补丁安装后，
可执行：

```bash
bash train_v4_pipeline.sh check
```

训练步数和Batch Size应根据实际数据规模、
显存及共享服务器资源情况确定。

### 7.4 上位机启动

进入部署目录：

```bash
cd deployment

chmod +x studio.sh studio_v4.sh
```

启动V4诊断版：

```bash
./studio_v4.sh
```

启动原V3上位机：

```bash
./studio.sh
```

跨 Windows 采集端和 Ubuntu 上位机核对关节及夹爪读数时，参见[反馈一致性诊断](deployment/FEEDBACK_DIAGNOSTICS.md)。

首次部署需要配置已有Python环境、
机械臂SDK及OpenPI客户端等依赖。

V4诊断版不授权真实运动。

## 8. 历史数据质量分析

V4开发过程中，对旧版90条真实示教轨迹进行了质量审查。

| 指标 | 结果 |
| --- | --- |
| 原始示教轨迹 | 90 |
| 成功示教轨迹 | 62 |
| 成功轨迹总帧数 | 31610 |
| 严格采集限位异常帧 | 10604 |
| 容差下仍异常的帧 | 10394 |
| 负夹爪反馈帧 | 6311 |
| 孤立尖峰 | 0 |
| 初步保留帧 | 21216 |
| 完整通过候选筛选的轨迹 | 0 |

主要异常集中于J2、J3及观察阶段。

完整候选轨迹数量为0，不代表所有历史数据均无训练价值。
该结果反映了当前质量筛选条件与旧示教数据之间的不一致。

同时发现piper_sdk的限位配置会影响关节反馈值，
因此V4增加了原始CAN反馈诊断机制。

具体异常原因仍需现场验证。

## 9. 当前开发进度

- [x] V4数据采集程序
- [x] 数据质量自动检查
- [x] V4训练数据转换程序
- [x] 完整动作窗口筛选
- [x] Pi0.5独立训练配置
- [x] 自动化训练脚本
- [x] 独立验证集评估工具
- [x] V4原始CAN诊断上位机代码
- [x] 训练相关离线测试
- [ ] V4上位机现场验证
- [ ] 双SDK坐标一致性验证
- [ ] 原始夹爪反馈验证
- [ ] 红蓝物块试采集
- [ ] 正式数据采集
- [ ] V4真实数据端到端转换验证
- [ ] Pi0.5 V4模型训练
- [ ] 真实机械臂自主抓取验收

## 10. 安全与使用限制

当前仓库为科研开发与实验验证用途。

软件离线测试通过不代表真实机械臂运动安全验证通过。
在缺少独立停止机制验证、工作空间检查及硬件反馈验证的情况下，
不得解除运动锁定或直接执行模型预测动作。

模型预测误差及训练损失不能直接等同于真实抓取成功率。

本仓库不包含模型权重、原始示教数据、
完整OpenPI环境及第三方SDK。

第三方源码、模型及依赖遵循各自授权协议。
仿真资源需要单独配置。

## 11. 相关项目

- OpenPI: https://github.com/Physical-Intelligence/openpi
- LeRobot: https://github.com/huggingface/lerobot
- PiPER SDK: https://github.com/agilexrobotics/piper_sdk

## 12. 版本说明

V4.0 Prototype

本版本重点完成真实数据质量管理、
训练流程升级及硬件反馈诊断，
为后续机械臂自主抓取实验提供软件基础。

## 13. 完整模型训练源码

本仓库包含适配PiPER H的OpenPI训练源码，
位于openpi/目录。

### 核心训练文件

| 文件 | 功能 |
| --- | --- |
| openpi/scripts/train.py | Pi0.5模型微调主程序 |
| openpi/scripts/compute_norm_stats.py | 训练数据归一化参数计算 |
| openpi/src/openpi/training/config.py | 模型与数据集训练配置 |
| openpi/src/openpi/training/data_loader.py | 数据加载与完整动作窗口筛选 |
| openpi/src/openpi/models/pi0.py | Pi0.5模型结构与损失函数 |
| openpi/pyproject.toml | Python项目及依赖配置 |
| openpi/uv.lock | 依赖版本锁定 |

### V4训练参数

| 参数 | 配置 |
| --- | --- |
| Config | pi05_piper_real_v4 |
| Base Model | Pi0.5 Base |
| Fine-tuning | LoRA |
| Batch Size | 8（暂定） |
| Training Steps | 10000（暂定） |
| Action Horizon | 20 |
| Action Dimension | 32（模型内部） |
| Robot Action Dimension | 7 |
| Training FPS | 20 |
| Precision | bfloat16 |

### 训练命令参考

完成依赖安装、真实数据验收、LeRobot数据集转换、
基础模型权重配置及服务器资源确认后，
进入openpi目录计算归一化参数：

```bash
python scripts/compute_norm_stats.py \
    --config-name pi05_piper_real_v4
```

启动模型微调：

```bash
python scripts/train.py pi05_piper_real_v4 \
    --exp-name=piper_real_v4 \
    --batch-size=8 \
    --num-train-steps=10000 \
    --no-wandb-enabled
```

训练步数及Batch Size根据实际数据规模、
GPU显存和共享服务器资源进行调整。

历史V2版本已完成10000步真实数据微调。
V4训练配置及相关数据处理程序已完成离线验证，
但尚未开展新版真实数据训练。

本仓库不包含基础模型权重及训练检查点。
迁移至其他服务器时，需要调整本地路径、
基础权重位置并配置相关依赖。

OpenPI及相关第三方代码遵循原始授权协议。
许可证保留在openpi/LICENSE及相关文件中。
