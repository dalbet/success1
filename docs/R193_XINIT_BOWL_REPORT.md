# r193 跨初态抓碗报告（`r193_xinit_bowl_v1`）

分支 `dev/xinit-bowl-grasp` 从 `r188-entry`（`5d9c746`）拉出。`main`、标签
`r186-success-v0.1.0`、`frozen/r186-6b283d5` 均未移动，`runs_lilo/r186*` 未改写。

起点是用户现场确认过的冻结复现：`C_6to1to7_r186_frozen_repro_init0`，commit
`6b283d5`，终态 `composite_success`。本批次不重跑该基线。

## 额度

`runs_lilo/r193/budget.json`：授权 9 个策略阶段、0 专家、至多 3 条开发链。
**实际使用 8 / 9**，`acceptance_pool` 仍为 `unused`（E 固定清单 15 阶段未动用）。
剩 1 单元不足以完成任何一条完整链，故停止真实执行，转入代码与报告。

四条链各 2 单元，均不退款：`_init2`、`_init2b`、`_init2c`、`_init1`。

## 四条链的结果

| run_id | init | 走到 | 首次失败 |
|---|---|---|---|
| `C_6to1to7_r193_init2` | 2 | stage 1 通过（41 动作） | stage 2 记账 bug，同一阶段 id 重复扣费 → `budget_not_authorised` |
| `C_6to1to7_r193_init2b` | 2 | stage 1 通过 | 分离动作一次抬 30 mm 拖动物体：碗 +4.7 mm、奶酪 −17.0 mm → `prior_atom_lost` |
| `C_6to1to7_r193_init2c` | 2 | stage 1 通过 | 只原地张开仍失去支撑：奶酪 xy 24.4 → 31.4 mm（门 30 mm）→ `prior_atom_lost` |
| `C_6to1to7_r193_init1` | 1 | stage 1 通过（47 动作）+ stage 2 规划/到达/建立开度/对齐/下降 39 步 | 下降末段右指垫擦碗沿板 `g30` 上沿 0.05–0.16 mm，碗转 0.0685 rad（3.92°），沿点移动 3.238 mm > 3 mm → `bowl_rotated_by_contact`（闭合前停止） |

没有一条链到达 stage 3，**没有新增新初态完整成功**，因此**未进入 E 固定配置验收**。

## 两个失败的性质不同

### init2：瓶颈在 stage 1 交接，不在抓取选点

`cheese_in_bowl` 判据在 policy 结束时成立，但奶酪仍压在指垫上，指垫位于碗口内侧并与
碗壁重叠 2.07 mm（`g20`）。此时任何释放都让奶酪滑走：旧版（抬 30 mm）拖着碗和奶酪一起动，
新版（先原地张开 12 步）因撤掉支撑让奶酪下落 15.6 mm、xy 漂到 31.4 mm。
这属于交接终止条件与奶酪入口适配，不在本轮授权的抓取修复范围，只记录未改。

### init1：选点有效，失败在接近路径

链内搜索给出 `g29` 在 `half_turn`、`yaw −25°`、`z_up 18 mm` 的位姿：两垫落在不同碗沿板
（`g30` / `g31`）、跨度 8.05 mm、低垫低于板上沿 8.70 mm。同批合法候选 22 个，
说明 init1 的碗本身可壁夹。逐步 trace：

| 步 | TCP z | 接触 | 碗相对转角 |
|---|---|---|---|
| 33 | 0.9554 | 无 | 0.0016 rad |
| 34 | 0.9539 | `gripper0_right_finger2_pad_collision × akita_black_bowl_1_g30`（−0.052 mm） | 0.0050 rad |
| 35–38 | 0.9530 → 0.9512 | 同一对，最深 −0.16 mm | 0.019 → 0.059 rad |
| 39 | 0.9509 | 同一对，−0.104 mm | 0.0685 rad |

碗体 xy 只动 0.22 mm，yaw 只变 −0.0009 rad；倾转轴 `[-0.95, 0.31, -0.02]`（近似世界 −x）。
穿深 0.05–0.16 mm 是擦碰而非硬推，但碗很轻，3 mm 行程的持续擦碰就足以让它倾 3.9°。
守卫在闭合之前停止，没有把擦碰当成抓稳，也没有放宽阈值。

## 代码改动

- `47132a4` 分离动作不再重复扣同一阶段 id。
- `49719d5` `separate_gripper_from_cheese` 改为「原地张开 12 步（`gripper_fn` 锁定位移）→
  2 mm 有界试探（至多 4 次），前序 atom 一破立刻停」；录像目录锚到 `--runs-root`、
  必须含 run_id、已存在 `chain.mp4` 拒绝运行。
- `41bb5bd` 漂移报告改用相对转角 `q1 ⊗ q0⁻¹`（`pad_sweep._relative_rotation`），
  不再把「相对单位四元数的绝对角」当作变化量；界限 `0.003 m / 0.0637 rad` 未改。
- `bd089a2` 录像目录不再重复添加 `C_6to1to7_` 前缀。

未改动：14 ± 1 mm 开度机制、20 mm 入口门、到位/漂移/载荷/静稳与最终成功判据、
物理参数、奶酪入口适配、壁夹选点判据。没有 live `qpos` 写入、瞬移、weld、阶段间 reset，
也没有按 init 编号写死补偿。

## 离线检查（CPU，不花额度）

```
python offline/test_separation_guard.py   -> SEPARATION_GUARD_OK
python offline/test_drift_reference.py    -> DRIFT_REFERENCE_OK
python offline/diagnose_init1_drift.py    -> 规划位姿与活体 geom 差 0.000 mm；
                                             40 步静止后沿点 0.027 mm，相对转角 0.000562 rad
```

`diagnose_init1_drift.py` 需要 LIBERO 依赖，用
`/home/host/page-dmh/openwam_harness/envs/rpent/bin/python` 并设置
`LIBERO_CONFIG_PATH=<lab>/envdeps/b5/config`。

## 下一步（需要新额度，未执行）

1. init2：修改 stage 1 的交接停止条件，要求「连续 N 步 atom 成立且指-奶酪无接触」，
   或交接后执行「落稳 → 释放 → 验证」。否则 stage 2 永远从手托奶酪开始。
2. init1：下降分两段（先到 rim + 6 mm，再以 ≤1 mm 步长进入，任一指-碗接触即停在接触前），
   或按「低垫相对上沿的余量」重排候选，优先下降路径与上沿交叠更短的位姿。守卫不放宽。
3. 两条各自需要至少一条完整链（各 ≤3 单元）；都通过后才谈 init0 回归与 E 验收。
