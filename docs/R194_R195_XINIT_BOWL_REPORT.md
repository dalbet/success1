# r194/r195 跨初态抓碗报告（`r194_xinit_bowl_v2`、`r195_xinit_bowl_v3`）

分支 `dev/xinit-bowl-grasp`。`main`、标签 `r186-success-v0.1.0`、`frozen/r186-6b283d5`
未移动，`runs_lilo/r186*` 未改写，`runs_lilo/r193` 的证据未改写。

本报告接续 `docs/R193_XINIT_BOWL_REPORT.md`。

## 额度

| 批次 | 授权 | 实用 | 链 | 状态 |
| --- | --- | --- | --- | --- |
| `r194_xinit_bowl_v2` | 6 阶段 | 4 | 2/2 | `stopped_no_complete_chain` |
| `r195_xinit_bowl_v3` | 6 阶段 | 4 | 2/2 | `stopped_no_complete_chain` |

合计 16 / 18 已用，`acceptance_pool` 仍为 `unused`（E 固定清单 15 阶段未动用）。
没有一条链到达 stage 3，因此**未进入 E 固定配置验收**。

## 已修的两个代码问题

1. **`3c81fc3`**（r194）开手下降改成“6 mm 门 + ≤1 mm 微步 + 接触即停”。
   微步目标只做牵引，到达仍按冻结的 `TOL_VERTICAL_M = 4 mm` 判定。
   当时 `C_6to1to7_r194_init1` 停在 6 mm 门上方 0.49 mm，是每目标 0.5 mm 容差
   与这条臂 0.4–0.5 mm 稳态滞后互相打架，不是硬件。
2. **`9d196bc`**（r194）规划阶段的接缝位姿候选也要求 `cosine ≥ THIN_COS_MIN = 0.94`。
   此前 `_shadow_sweep` 只查包围盒相交，到达检查却查薄轴余弦，
   `C_6to1to7_r194_init1b` 因此以 `wall_not_in_pad_sweep` 被判失败（yaw −25°，cos 0.9065）。
3. **`cf7dcee`**（r195）放物阶段的停止改成有界交接窗口：`object_object` 阶段要求
   连续 `HANDOFF_CLEAR_CHECKS = 3` 次检查 atom 成立且无指-奶酪接触才停，最多再等
   `HANDOFF_MAX_EXTRA_CHECKS = 6` 次，到界即停并写明用的是哪条规则。判定与阈值未改，
   `fixture_joint` 阶段保持一次读数即停。

## r195 两条链

| run_id | init | 走到 | 首次失败 |
| --- | --- | --- | --- |
| `C_6to1to7_r195_init1` | 1 | stage 1 **通过**；stage 2 抓碗到位、抬升段规划 | `plan_failed:upright:ik_failed_or_terminal_contact_refused` |
| `C_6to1to7_r195_init2` | 2 | stage 1 **通过**；stage 2 入口闸门/载荷/对齐 | `control_short_of_frozen_tolerance` |

### init1 stage 1 首次完整通过

r194 的入口修复在 init1 上跑通：进场、下降、闭合、抬升、`hold_check` 全部成立
（`held_confirmed = true`、`payload_ready = true`、双侧指垫接触），`cheese_in_bowl` 原生判据通过。

### init1 stage 2：抬升段规划拒绝

```
pos_error 0.646 mm / rot 0.0114 rad        （解是存在的）
terminal_violations: robot0_link7, gripper0_right_hand
                     vs wooden_cabinet_1_g18 (cabinet_top)，depth -0.00056 / -0.0064
seeds: current, declared_0                 （同一个 q；抬升段只有一种腕部朝向）
```

抓碗本身成功（arrived → closed → lift → hold 全通过）。失败在抬升段候选唯一：
终点检查拒绝它，没有第二种手腕朝向可试。

### init2：交接收住了

`release` 发生在 `i=40`、横向偏置 24.371 mm，stage 端 atom 读数
`xy = 28.116 mm < 30 mm`、`contact = true`、`rim_margin = 45.4 mm`；
`payload_before_bowl_to_stove` 为 `ready`（5/5 支撑检查）。stage 2 的 118 步进场之后
奶酪仍在碗里，`prior_recheck` 与 `payload_ready` 同时通过。

r193 的同一条 init2（`_init2` / `_init2b` / `_init2c`）三次都是 stage 1 读数成立、
stage 2 随后 `prior_atom_lost`。这次不同。

**归因**：本次 stage 字典里没有 `handoff_window`，说明 6→1 阶段没有走
“policy 读数成立 → 停”的路径（policy 自己松手，到 stage 端复检才成立）。
所以这次好转**不能记在 `cf7dcee` 头上**，与 r194 的进入/到达改动一致。

### init2 stage 2：抓碗下降几乎不动

```
target_tcp z 0.946487；下降起点 z 1.0655（相差 118.3 mm）
coarse 11 步 stalled，只下降 0.648 mm；micro 8+8 步 0.134 / 0.049 mm
命令 z 达 -0.39（≈19 mm/步），实测 ≈0.05 mm/步
final vertical_error 0.118311 m → control_short_of_frozen_tolerance
```

对齐相位也异常：`align_plan.command = half_turn`、`servo_reason = max_steps`，
用满 100 步（init1 只用 31 步）。

根因已在离线复现（`f6896e9`）：`motion_trace` 里命令是“大／近零交替”
（`-0.39, -0.003, -0.394, ...`），因为 `servo_toward` 把 `part.goal_pos` 读回来当参考，
而 robosuite 的 OSC 在默认 `achieved` 模式下按 `goal = 当前位姿 + delta` 重建目标：

```
d_n = desired_n - goal_{n-1} = desired_n - (pos_{n-1} + d_{n-1})
```

臂跟得上时两种写法等价；臂跟不上时它把上一步的命令又减了一次，命令自我抵消、臂几乎不动。
修法按控制器自己的口径取参考，由 `controller.goal_reference = "achieved"` 启用，
默认仍为 `"stored"`（老 plan 一字不变）。离线用例
`runs_lilo/r195/offline/test_servo_goal_bridge.py`：旧参考在 0.3 mm/步的慢臂上 8 步判停、
位移 0.0 mm；新参考 51 步到位（3.7 mm 残差）。

## 下一步（未执行，需新批次）

1. **抓碗下降不动已定位（`f6896e9`）**：`servo_toward` 把控制器读回来的
   `part.goal_pos` 当参考，而 robosuite 的 OSC 在默认 `achieved` 模式下
   `goal = 当前位姿 + delta`，于是命令自我抵消：命令 19 mm/步、实测 0.05 mm/步、
   离目标 118 mm，最后被 stall 判停。现在参考按控制器自己的口径取，
   由 `plan["controller"]["goal_reference"] = "achieved"` 启用，默认 `"stored"`，
   老 plan 行为不变。离线用例 `runs_lilo/r195/offline/test_servo_goal_bridge.py` 复现旧行为、
   验证新行为。**尚未在真实环境验证**，需要一条链。
2. 抬升段候选唯一：给 upright 段加同 yaw 等价的候选朝向（判定不变），
   首个 `terminal_ok` 的 IK 即用。属于 planner 搜索放宽，需要单独授权。
