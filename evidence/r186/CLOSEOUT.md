# r186 收尾

成功链是 `C_6to1to7_r186_retreat_init0`，同一次终态读数上三个原生目标同时成立：奶酪在碗里、碗在炉灶上、炉子 Turnon。`complete_observation` 为真。`joint.passed` 为假，只因为场景 latch 没置位；该 latch 只覆盖奶酪入碗，不代替组合合取。

## 分工

- 奶酪入碗：原 π0.5，38 个策略动作，8 次生成。
- 抓碗：几何技能。名义指垫半间隙 14 mm，±1 mm 区间。`held_confirmed` 与 `payload_ready` 都为真。
- 搬运放置：规划器，147 步，有支撑后释放，再竖直抬手 50 mm。规划模型里的碗和奶酪只做碰撞体。
- 开炉子：原 π0.5，52 个策略动作，11 次生成，连接器 45 步。

## 四条链

| run_id | 结果 | 物理步 |
| --- | --- | --- |
| `C_6to1to7_r186_band_init0` | 首次带载双指抓持并抬起。下降规划把碗心放在 cook site 上方 3 mm，比炉面低 20.9 mm，被拒绝 | 524 |
| `C_6to1to7_r186_place_init0` | 放置高度改为 burner 顶面。运输把碗航向拧向单位阵，旋转误差 1.61 rad，20 步后抓持丢失 | 544 |
| `C_6to1to7_r186_level_init0` | 保留实测航向后完成放置和释放。炉子规划 `start_in_collision`，策略未开始 | 655 |
| `C_6to1to7_r186_retreat_init0` | 释放后抬手，三目标同时成立 | 773 |

物理步合计 2496，上限 6000。复位沉降 10 步不在各链总量里。诊断重置没有 `env.step`。成功链分项：分离 9 + 连接 373 + 开度 22 + 策略 90 + 几何抓取 127 + 运输 147 + 等待 5 = 773，与 `sim_action_count` 和 `actions_sent` 一致。

账本 `configs/r186_budget.json` 记了 9/12。`level` 的炉子阶段已经调用规划器，但失败发生在计费点之前，所以没有入账。按“规划一开始就计阶段”，这是第 10 个阶段，剩下 2 个，不够再跑一条三阶段链。未退款，批次 `closed_stopped`。专家 0/2。没有做另一个初态。

## 复现

```text
cd /home/host/page-dmh/machenta_exp/handoff_arch_lab && CUDA_VISIBLE_DEVICES=2 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=/home/host/page-dmh/machenta_exp/handoff_arch_lab:/home/host/page-dmh/machenta_exp/handoff_arch_lab/envdeps/b5 LIBERO_CONFIG_PATH=/home/host/page-dmh/machenta_exp/handoff_arch_lab/envdeps/b5/config /home/host/page-dmh/openwam_harness/envs/rpent/bin/python -u scripts/run_lilo_bapl_chain.py --profile C --run-id C_6to1to7_r186_retreat_init0 --stages cheese_to_bowl,bowl_to_stove,turn_on_stove --plan configs/r186_plan_6to1to7_retreat.json --execute --policy-url http://127.0.0.1:14565 --ledger configs/r186_budget.json --transport gen_server --runs-root runs_lilo/r186/chains
```

视频：`runs_lilo/r186/chains/C_6to1to7_r186_retreat_init0/chain.mp4`。判定：`verdict.json`。本轮 14565 上的 openpi（pid 1513399）已停止。
