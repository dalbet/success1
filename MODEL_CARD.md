# 模型

成功链使用的策略是原 π0.5 LIBERO checkpoint，经 openpi 服务提供动作。几何抓取和搬运不使用这个模型。

| 项 | 值 |
| --- | --- |
| 目录 | `/home/host/flashrt-store/models/pi05-libero-pytorch` |
| 文件 | `model.safetensors` |
| 大小 | 14467165872 字节 |
| sha256 | `0f8c489e37b01c72251c45f2e73595894f3933fc6297f4f1cf95fc8737db4c74` |
| norm_stats | `assets/physical-intelligence/libero/norm_stats.json` |
| norm_stats sha256 | `b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84` |
| 服务精度 | bf16 |
| 去噪步数 | 10 |
| 后端 | openpi |
| 服务程序 sha256 | `0a675711d6d30dcaeeea3e0589ebf0faa05889780e1f713d4feef67be7774f15` |

权重没有放进 Git。本仓库没有验证过从公网自动下载这份文件。使用前把 `SUCCESS1_MODEL_DIR` 指到本地副本，并运行：

```text
SUCCESS1_MODEL_DIR=/path/to/pi05-libero-pytorch PYTHONPATH=. python scripts/preflight_freeze.py
```

哈希不一致就停止。服务程序位于本机 `flashrt-exp/pi05_round/tools/pi05_gen_server.py`，不在本仓库内。它的 checkpoint 常量就是上面的默认目录。

openpi 安装包是 `openpi-client` 0.1.0 与 `rpent-openpi` 0.2.2，没有单独的上游 git revision。
