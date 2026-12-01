# success1

一次 LIBERO 热奶酪链的冻结记录：奶酪放进碗，带载把碗放到炉子上，再打开炉子。

这是 **π0.5 + 几何抓取 + 运动规划** 的混合控制，标记为 `hybrid/oracle-assisted`。

- 不是 π0.5 自主完成整条链。
- 不是完整的 LiLo/BAPL 复现。
- 成功后端是 **openpi**，不是 FlashRT。

成功运行：`C_6to1to7_r186_retreat_init0`。  
标签：`r186-success-v0.1.0`。

完整结果由同一次终态上的三个原生目标、过程保持、载荷保持和静稳共同决定。场景里的单任务 latch 单独记录。原始 `joint.passed` 为假，因为 latch 没有置位；发布时没有改这个字段。

## 分工

| 阶段 | 执行者 |
| --- | --- |
| 奶酪入碗 | 原 π0.5 |
| 抓碗、开度、下降、闭合、试抬 | 几何技能 |
| 运输、放置、释放、抬手脱离 | 规划器 |
| 开炉子 | 原 π0.5 |

## 布局

- `lilo_bapl/`、`pi05_libero/`：这次链实际导入的自有代码
- `configs/r186_plan_6to1to7_retreat.json`：成功配置，未改控制参数
- `evidence/r186/`：判定、流水、视频、关键帧、失败清单
- `models/manifest.json`：权重与环境哈希。权重本身不在 Git 里

## 路径

机器人算法不读取下面这些变量。它们只给启动和校验用。

- `SUCCESS1_MODEL_DIR`：本地 π0.5 目录，默认 `/home/host/flashrt-store/models/pi05-libero-pytorch`
- `LIBERO_CONFIG_PATH`：LIBERO 配置目录
- `--policy-url`：openpi 服务，成功运行使用 `http://127.0.0.1:14565`
- `--ledger`、`--runs-root`：账本和输出目录

冻结的 openpi 服务程序把 checkpoint 写死在上述默认目录。目录不一致时，`scripts/preflight_freeze.py` 会拒绝，而不是换一个模型继续跑。

## 预检

```text
PYTHONPATH=. python -m unittest tests.test_gripper_aperture
PYTHONPATH=. python scripts/preflight_freeze.py
```

预检只检查导入、配置和可选的权重哈希。它不是任意机器上的一键成功复现。仿真还需要本机的 MuJoCo、robosuite、rpent-libero 和那份不进 Git 的权重。

## 演示

`web/` 只回放这条冻结记录，角标为「回放」。实时控制未接入。启动和端口转发见 `docs/DEMO.md`。固定配置的 5 条小样本在 `docs/R187_REPORT.md`，与成功标签分开提交。

## 已知限制

四次尝试里只有最后一次三个目标同时成立。明细在 `evidence/r186/ATTEMPTS.json`。没有把失败从记录里删掉。
