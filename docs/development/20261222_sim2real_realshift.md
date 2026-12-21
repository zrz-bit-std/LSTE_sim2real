# Sim2Real `realshift` 迁移与参数核验（`cut50try` Clean-Room Slim Kernel）

2026-12-22，基线为 `LSTE_sim2real/newgen@8ede178`，算法源为 `LSTE/cut50try@872d72468a5c680a25fde239e2b3512838f7ac26`。严格遵循此前 `newgen` 的迁移规范：保持全部规则与算法逻辑完全一致，仅调整因 `sim2real`（`real_world_v2.world` 物理尺寸、Pro3 足迹/代价地图与 `real_lab.json` 词表）产生的对应超参。

## 1. 规则与代码一致性核验

- 完整迁入 `cut50try` 单进程 20 Hz 确定性导航内核（`lste_slim_navigator.py` + `slim/*.py`）与物理安全网关（`lste_slim_safety_mux.py`），同步执行 M5 旧内核退役清理（物理移除 284 个无引用旧导航 / RL / 桥接 / 多级状态机文件），默认启用 `LSTE_KERNEL: slim`。
- 保留 `LSTE_sim2real` 全部场景（`real_world_v2.world`、`real_lab.world`、`scene_impl/`）、任务定义（`real_lab.json`）、GMapping 初始地图边界（`[-2, 56] × [-2, 34] m`）、三维点云转激光（`min_height: -0.63`）、三维障碍层与窄走廊代价地图（`body_cloud_costmap.yaml`、`teb_navigation.launch`）及运行后自动轨迹可视化工具（`visualize_run.py` / `watch_run_visualization.py`）。
- 在两仓库并列目录下可直接复核全部 59 个运行时 Python 模块的词法 Token、文件集合与可执行权限：

```bash
cd /home/kjy/Project/workspace/zrz_ws/LSTE_sim2real
python3 scripts/tools/verify_realshift_parity.py --lste ../LSTE
python3 scripts/tools/audit_code_complexity.py
```

59 个运行时 Python 模块中，58 个文件与 `LSTE@872d724` 逐字节完全一致，仅 `slim/slim_topo_graph.py` 含 1 处数值下界替换（`0.48 -> 0.38`，使 `planning_clearance: 0.45` 的 `0.88×` 视点净空阈值 `0.396 m` 正常生效而不被 `0.48 m` 截断）。复杂度门禁全部通过（9 个核心模块、`<= 3,800` 有效 LOC、48 项物理参数）。

## 2. `slim_defaults.yaml` 相对 `LSTE@cut50try` 的 `sim2real` 超参映射

48 项配置键名、分组与物理含义与 `LSTE@cut50try` 完全一致，仅以下 11 项随 `sim2real` 车体/场景/任务配置做对应调整：

| 参数 | `LSTE` (`env04`) | `sim2real` (`realshift`) | 调整依据 |
| --- | :---: | :---: | --- |
| `robot_radius` | `0.30` | `0.25` | 对齐 `sim2real` Pro3 足迹半径（`teb_navigation.launch` `0.25 m`） |
| `min_obstacle_dist` | `0.22` | `0.10` | 对齐 `sim2real` 窄走廊（`1.79 m`）TEB 最小障碍距离（`0.10 m`） |
| `planning_clearance` | `0.56` | `0.45` | 对齐 `sim2real` 严格通行净空（`0.45 m`） |
| `max_linear_speed` | `0.54` | `0.50` | 对齐实验室巡航速度上限（`0.50 m/s`） |
| `brake_min_gap` | `0.45` | `0.30` | 对齐实验室前向运动学制动安全距（`MUX_GOVERNOR_MIN_GAP: 0.30 m`） |
| `xy_goal_tolerance` | `0.50` | `0.35` | 对齐实验室 TEB 与拓扑到点容差（`0.35 m`） |
| `task_json` | `.../yellow_cup.json` | `.../real_lab.json` | 实验室数字孪生任务描述文件 |
| `task_id` | `yellow_cup` | `real_lab` | 实验室任务 ID |
| `wedetect_runtime` | `tensorrt` | `pytorch` | 对齐 `sim2real` `pipeline_defaults.yaml` 默认检测后端 |
| `pos_logistic_mid` | `0.40` | `0.30` | `real_lab.json` 含 9 个正向房间词元（`yellow_cup.json` 为 7 个），按 `7/9` 比例校准使 3 类办公线索得分保持 `0.562`（与源仓 `0.563` 对齐）、目标房 `E3` 达 `0.974` |
| `prefetch_lookahead_m` | `1.35` | `1.15` | 按 `0.50 m/s` 巡航速度与 `0.35 m` 到点容差比例收敛 B1 预取前瞻距离，匹配 `0.85 m` 热交接边界 |
