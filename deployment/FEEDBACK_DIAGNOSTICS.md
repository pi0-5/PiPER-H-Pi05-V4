# PiPER-H 反馈一致性诊断

每个静止姿态只采集一次，再用 Windows 的 pyAgxArm 和 Ubuntu 上位机使用的 piper_sdk 解码同一份 CAN 数据。这样可以直接比较两个 SDK 的解码结果，换电脑时无需复现姿态。若要调查 Windows 的 USB-CAN 接收是否缺帧，可在 Windows 上另采一组，用同样的方法分别解码。

## 实验室操作

在两台机器上分别使用原采集器、原上位机的 Python 环境。以下命令从 `PiPER-H-Pi05-V4-main` 根目录运行。真机采样时使用已经可读的 CAN 接口，保持姿态和夹爪开度静止。脚本在物理总线上只调用接收。pyAgxArm 的 `connect()` 和 `init_effector()` 只运行在进程内的虚拟总线上。piper_sdk 直接调用解码入口，禁用 CAN 自动初始化。

1. 在 Ubuntu 采集一个姿态，例如 `pose-01`。

   ```bash
   python deployment/runtime/diagnose_feedback.py capture --channel can0 --pose pose-01 --output pose-01.can.json
   ```

   如果这次要采的是 Windows 接收端，在 Windows 上改用下面的采集命令。

   ```powershell
   python deployment/runtime/diagnose_feedback.py capture --interface agx_cando --channel 0 --pose pose-01 --output pose-01.can.json
   ```

2. 将同一份 `pose-01.can.json` 复制到两台机器。在 Windows 回放，`--firmware` 传原采集配置 `robot.firmware` 的值。V4 随附配置是 `DEFAULT`。如果现场录制用的是 `V189`，把参数改成 `V189`。报告记录该驱动选项和 SDK 包版本，驱动选项与物理固件版本需分别记录。

   ```powershell
   python deployment/runtime/diagnose_feedback.py windows pose-01.can.json --firmware DEFAULT --output pose-01.windows.json
   ```

3. 在 Ubuntu 用上位机的 Python 环境回放。脚本同时读取禁用裁剪和启用裁剪的 SDK 反馈，并记录该 SDK 实例的本地限位。

   ```bash
   python deployment/runtime/diagnose_feedback.py ubuntu pose-01.can.json --output pose-01.ubuntu.json
   ```

4. 将三个 JSON 放到同一台机器上比较。脚本校验采样文件的摘要，避免混用姿态。输出中的差值均由同一采样行直接相减，`n` 是实际纳入统计的行数。

   ```bash
   python deployment/runtime/diagnose_feedback.py compare pose-01.can.json pose-01.windows.json pose-01.ubuntu.json
   ```

用新的姿态名重复采样。至少保留两组明显不同的 J2/J3 角度，以及夹爪自然闭合和已知开度的读数。把实测开度和姿态名记在实验记录里，以便区分固定偏置、方向错误和比例错误。脚本保留原始十六进制帧、关节组接收时差和夹爪模式。时间戳衡量本机软件接收时效，跨平台的逐行对应由同一份 CAN 文件保证。

## 判断读数

- **J2 和 J3。** 原始 CAN 的 `0x2A5` 第二个值是 J2，`0x2A6` 第一个值是 J3。两者都是有符号大端 32 位整数，每计数 0.001°。pyAgxArm 转为 rad，脚本统一换为度。仓库中的硬件参考范围为 J2 0° 至 180°、J3 −170° 至 0°。如果原始 CAN、pyAgxArm 和未裁剪 SDK 同时看到 J2 为负或 J3 为正，越界已出现在总线上。若只有启用裁剪的 SDK 显示 0°，就是软件限位遮蔽。若两套未裁剪读数仍有差值，用多个姿态检查驱动选项、方向、偏置和比例。SDK 对运动命令或 DH 参数的偏置不能直接用作反馈修正。
- **夹爪。** `0x2A8` 的前四字节是有符号位置，最后一字节标识模式。按公开协议实现，`0x00` 为宽度，位置单位 0.001 mm，`0x01` 为角度，单位 0.001°。脚本原样保留未知模式的字节和有符号值，宽度统计只纳入 `0x00`。piper_sdk V2 的公开解码代码读取位置、力和状态，V3/V4 上位机按宽度展示该字段。如果总线宽度已为负，且 pyAgxArm 和未裁剪 SDK 同样为负，用闭合和已知开度两组数据核查零点与比例。若裁剪版才变成零，零值来自 SDK。若只有 Windows 读到负值，先核对模式、SDK 版本和回放差值。
- **缺帧与采集筛选。** 比较只采纳三组关节齐全且通过 V4 原始反馈时效检查的样本。夹爪单独检查时效，缺失时显示为缺测。Windows 原采集器检查关节和法兰各组时间戳，夹爪读取尚未单独检查更新时间。V4 采集先按机型限位给 0.01 rad 容差，随后又用 `sample_reason()` 按较严格的部署限位交集筛选，夹爪也用暂定区间筛选。筛选失败记录到事件文件，派生数据对允许范围内的小负宽度另作归零。这些规则会改变留下的训练样本，诊断直接比较筛选前的读数。
- **定位范围。** 裁剪行为已从上位机配置和厂商公开源码确认。反馈负值来自零点、实际反馈坐标、固件还是历史采集状态，需要现场样本才能判定。Windows 回放验证采集所用 SDK 的解析，Windows 物理采集用于补查接收端丢帧。报告中的项目限位用于解释差异，实机反馈坐标与控制坐标的对应需要另外实测。

参考：[pyAgxArm 关节解析](https://github.com/agilexrobotics/pyAgxArm/blob/master/pyAgxArm/protocols/can_protocol/drivers/piper/default/parser.py) · [pyAgxArm 夹爪解析](https://github.com/agilexrobotics/pyAgxArm/blob/master/pyAgxArm/protocols/can_protocol/drivers/effector/agx_gripper/default/parser.py) · [piper_sdk V2 反馈处理](https://github.com/agilexrobotics/piper_sdk/blob/master/piper_sdk/interface/piper_interface_v2.py)
