# 第三方

本仓库只包含这次链用到的自有控制代码和证据。下列组件留在本机环境里，没有整份 vendoring。

| 组件 | 本机版本 | 来源 |
| --- | --- | --- |
| MuJoCo | 3.3.0 | Google DeepMind |
| robosuite | 1.5.2 | https://github.com/ARISE-Initiative/robosuite |
| LIBERO 发行 | `rpent-libero` 0.2.0，导入名 `libero` | 基于 Bo Liu 等人的 LIBERO；本机没有单独的上游 git revision |
| gym | 0.26.2 | Farama / OpenAI Gym |
| numpy | 1.26.4 | NumPy |
| torch | 2.7.1+cu128 | 仅 openpi 服务进程 |
| openpi-client | 0.1.0 | Physical Intelligence openpi 客户端 |
| rpent-openpi | 0.2.2 | 本机 openpi 服务包装 |

仿真解释器是 Python 3.10.12。策略服务解释器是 Python 3.11.16。

π0.5 权重的许可证以模型目录里的 README 和上游发布为准。本仓库不重新分发这 14 GB 文件。

成功服务命令：

```text
CUDA_VISIBLE_DEVICES=1 TORCHDYNAMO_DISABLE=1 \
  python -u /home/host/flashrt-exp/pi05_round/tools/pi05_gen_server.py \
  --mode openpi --port 14565 --num-steps 10
```
