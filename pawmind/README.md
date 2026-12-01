# PawMind (`小爪`) — 本地 Qwen 大脑 + Super-GPC 小脑 具身机器狗

`PawMind` 是建立在 `super-gpc` 目录下的应用模块，默认连接本机 **Ollama `qwen2.5:7b`（System 2 大脑）** 与 **Go2 Super-GPC Stage 3（System 1 50Hz 小脑）**，在 **Viser 3D 浏览器界面** 中实现自然语言对话、动作剧本编排、持久坐下/趴下保持、虚拟道具互动与物理体感反哺。

## 快速启动

确保本机 Ollama 服务运行中（已安装 `qwen2.5:7b`），按[仓库首页](../README.md)下载策略和动作库后，在仓库根目录运行：

```bash
.venv/bin/python -m pawmind --port 8080
```

浏览器打开 `http://localhost:8080` 即可直接和 **小爪** 对话互动。

默认加载 `pawmind/assets/home/house.xml` 中的小家，含外墙、入户门、窗玻璃和家具。
室内隔墙及两个室内门框已移除，房屋模式隐藏紫色门口标记。
房屋和所需贴图随 PawMind 保存，可用 `--house /path/to/scene.xml` 指定其他场景。

如需临时指定其他本地模型（例如 `qwen2.5:3b`）：
```bash
uv run python pawmind/run.py --model qwen2.5:3b --port 8080
```

## 仿真策略

默认使用已通过平地仿真验收的 Stage 3 第 1000 轮。启动日志会打印实际文件的 SHA-256 和电机配置。

- 检查点为 `checkpoints/go2_stage3.pt`，SHA-256 为 `ed00bb2c39f73b69fd8d96e492d9b6310c7b8d9a09d514585d96e015ca8e1a65`。其中包含 constraint-40 先验、跟踪器和摇杆适配器。
- 默认优先读取本地完整动作库 `data/go2_quadmotion_v4`，公开版回退到 `data/go2_rollover_expert`。下文有关动捕和姿态保持的说明对应完整动作库。摇杆由 Stage 3 控制，点选动捕动作、坐下和趴下保持仍由内嵌跟踪器执行。自动待机开启时会主动播放这些动作。
- Go2 v4 使用 50 Hz 控制、400 Hz 物理仿真，关节 PD 为 70/3，动作比例为 0.5。CUDA 推理沿用验收的 BF16 先验与 TF32 设置；CPU 使用 FP32。
- 显式使用旧 v2 策略时，PawMind 会按文件哈希选择原有电机配置。可用以下命令复现旧版组合。

```bash
uv run python -m pawmind --ckpt runs/go2_v2_s3/checkpoints/latest.pt --motions data/go2_quadmotion_v2
```
