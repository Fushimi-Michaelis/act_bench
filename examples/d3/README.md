# D3 多任务共享 ACT

在 ACT 仓库根目录运行。全部 D3 任务的示范混合训练一份共享权重，模型根据图像和实测状态预测动作。模型读取头部、左腕、右腕各一张 RGB 图和当前 55 维实测状态，一次预测 40 个控制区间的绝对目标。训练与部署将三路 RGB 缩放到 240×320，使用 ImageNet 统计。状态与动作分别使用训练集的逐维均值和标准差。视觉骨干使用 ImageNet 预训练 ResNet-18，其余参数按 ACT 默认方式初始化。模型学习带填充掩码的 L1 重建损失和 KL 正则项。

## 环境

训练和部署使用同一份 HUMANO 冻结的 LeRobot ACT。HUMANO 提交为 `8632138c5d1fc8661d69c02d78771a1b7560cccf`，对应的 LeRobot 上游版本为 v0.6.0。使用 Python 3.11 环境；以下命令中 `MM_MODEL` 指向包含 ACT 和 reference 的训练工作区。首次训练时 torchvision 读取或下载官方 ResNet-18 权重，离线节点可预先将 `resnet18-f37072fd.pth` 放入 `$TORCH_HOME/hub/checkpoints/`。[参考源码版本](https://github.com/Symbiosis-Robotics/HUMANO/blob/8632138c5d1fc8661d69c02d78771a1b7560cccf/baselines/lerobot_runtime/UPSTREAM.md)

```bash
export PYTHONPATH="$MM_MODEL/reference/HUMANO/baselines/lerobot_runtime${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r examples/d3/requirements.txt
```

## 示范和训练

`DATA/train` 和 `DATA/held_out` 是所有任务按原始 episode 划分的两份 LeRobot v2.0/v2.1 导出，各自含 meta、Parquet、三路 MP4 和各任务的描述。两列 `observation.state` 与 `action` 均为 float32[55]，顺序为世界系底盘 x、y、yaw，底座系左右掌各 6 个 xyz 与旋转向量，左右手各 20 个关节角。第 t 行的状态为观测时刻实测值，动作为该控制区间结束时的示范目标。相机列前缀为 `observation.images.`，后缀依次为 `cam_head`、`cam_left_wrist`、`cam_right_wrist`。每段视频从该 episode 起点计时，采样率 40 Hz。窗口取 t 到 t+39 行；末尾重复最后一行并生成掩码，训练损失和验证误差都排除填充目标。

设定两份数据的父目录 `DATA`、新运行目录 `OUT`、单节点 GPU 数 `NPROC`、每卡批量 `BATCH` 和总更新次数 `STEPS`，运行：

```bash
torchrun --standalone --nproc-per-node="$NPROC" examples/d3/train.py \
    --train "$DATA/train" --held-out "$DATA/held_out" \
    --output "$OUT" --batch-size "$BATCH" --steps "$STEPS"
```

若已按任务分别导出，`--train` 和 `--held-out` 均可各接多个目录。每个目录独立解析本地任务编号，训练按帧混合打乱，状态和动作统计按全部训练帧汇总。验证数据单独读取。

默认在最后一次更新完成后验证并保存。可用 `--save-every` 指定中间验证和导出的更新间隔。每个 `step_<step>/` 包含完整模型、配置、训练时的预处理与反归一化参数，以及记录训练任务列表、数据路径和留出集归一化 MAE 的 `d3.json`。在模型服务的 Python 环境中安装 benchmark 的 `inference` 额外依赖。评测时将 `D3_ACT_CHECKPOINT` 指向这一目录，用相同运行库启动 benchmark 的 `d3_act` 服务。同一服务可批量执行不同任务的 episode，任务号和指令不作为网络输入。
