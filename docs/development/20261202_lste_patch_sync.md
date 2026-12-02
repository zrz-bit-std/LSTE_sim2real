# LSTE 公共代码同步与 real_lab 参数适配（2026-12-02）

## 同步规则和来源

LSTE 与 LSTE_sim2real 共用导航、语义搜索和控制逻辑。场景 world、任务、
出生点、地图范围及尺寸相关阈值分别维护。此次以 LSTE `debug` 的
`c715f9f0dbb706d59894b56b39aea53046841cfe` 为源，更新 sim2real
`cb2063d94a84a150d8b91248190fd0465c6acb86`，汇总为一个同步提交。

最近一次功能对齐点是 LSTE `46b03ea` / sim2real `cb2063d`。新增补丁：

| LSTE 提交 | 内容 |
| --- | --- |
| `c7bb5d0` | 热点快照字段、Place 范围过滤、不可达热点有界结束 |
| `f87f0dc` | 出生方向回程去重、语义提前确认、房间内 WI 排序、状态限速、LOCKED 视觉居中 |
| `d6eba1d` | 回程状态衔接、转向阶段提前确认、不可修改规划请求的状态修复 |
| `cc1e032` | 快照时间变量异常、走廊远距离提前结束、岔路减速、出房回退 |
| `95ab5a8` | 恢复父 Place 挂起认证、阻止越界子节点接管、保留自身已认证门 |
| `105e3b9` | 远端 WI 完成距离约束、残留前沿工作项有界重新打开 |
| `59c6754` | 目标跟随继承最近 canonical route_id、同步接近事务和观测确认 |
| `c715f9f` | 抑制零距离 context 目标、单一失败室内分支原地结束认证 |

三个提交中的 env04 world 编辑未引入 real_lab。另对齐了基线遗留的
门穿越深度动态计算、重试推进距离及配置读取方式，使公共算法只保留数值差异。

## real_lab 配置

| 参数 | 本次配置 |
| --- | --- |
| world / task | 保留 `real_lab.world` / `real_lab.json` / `real_lab` |
| 出生点 | 保留 `(15.0, 9.0, 0.1)`，yaw `0` |
| 全局地图边界 | 保留 x `[-14, 40]`、y `[-11, 23]` |
| Frontier clearance / fallback | 保留 `0.45 / 0.25 m` |
| TEB xy tolerance | 保留 `0.35 m`，Frontier 与 TEB 一致 |
| 机器人半径 / 局部栅格 | 保留 `0.25 m / 0.05 m` |
| PASS / SUS / LOCKED 速度上限 | `0.50 / 0.40 / 0.30 m/s` |
| 岔路口速度上限 / 侧向开口量程 | `0.35 m/s / 2.40 m` |
| governor deceleration / min gap | 保留 `0.60 m/s² / 0.30 m` |
| GP 分支稳定窗口 | 保留 `0.50 s`，未采用 env04 的 `0.20 s` |
| 门重试横向范围 / 冷却默认值 | 保留 `0.75 m / 120 s` |
| 提前确认语义分数 / 优势阈值 | 同步无量纲校准值 `0.16 / 0.15` |

新增 mux 参数经过 YAML → CFG_* → controller 配置 → tmux 命令完整传递，
支持已有环境变量覆盖方式。视觉视场角和角度控制器保持同一机器人模型的公共实现。
新速度和开口阈值是保守的初始适配值，尚无本次新参数的 Gazebo 成功运行证据。

## 验证

在 kjy-MS-7D90 的 `lste/ws:20261130` 临时容器中，以只读挂载验证源码。
单测使用容器内部独立 ROS master，不启动 Gazebo，不使用宿主机 ROS 服务。

- 38 组测试，450 项：436 通过，14 项旧失败；相同环境下对应旧版本有 15 项失败。
  对照失败测试 ID，未出现新增失败；其中一个旧失败已消失。
- 新增/同步的 Q1–Q5、热点、速度/视觉居中以及 real_lab 配置传递专项全部通过。
- 两个包分别执行 CMake configure、build、install 均通过。
- 用隔离 Python 从 install/lib/lste_core、install/lib/lste_topo_access 导入
  `lste_cmd_vel_visual_align` 和 `global_frontier_wi_ordering`，并执行基本行为校验通过。
- 对两个 launch 执行 `roslaunch --dump-params`，核对 clearance、到点容差、
  提前确认阈值及 `max_vel_x:=0.50` 均通过。
- 320 个共享 Python 模块经 AST 对比：除数值常量外无差异。数值差异仅存在于
  `global_frontier_config_exploration.py`、`global_frontier_portal_recovery.py`、
  `global_frontier_portal_selection.py`、`gp_branch_frontier.py`。
- world、model 和 LSTE 源仓库未变；原有本机 `model/WeDetect` 软链接未纳入提交。
- 本次未重新运行 Gazebo 端到端探索，不能把此前的 task_done 记录作为本版本验证。

仍失败的旧测试及更新前/后失败数：

| 测试模块 | 更新前 | 更新后 | 主要历史问题 |
| --- | ---: | ---: | --- |
| `test_gp_branch_completion` | 2 | 2 | Probe 缺少规划状态字段 |
| `test_gp_branch_frontier_route` | 4 | 3 | 旧回调签名和夹具门记录 |
| `test_gp_branch_prefetch` | 3 | 3 | 引用已迁移的 transaction 方法 |
| `test_gp_branch_semantics` | 3 | 3 | 旧回调签名和已迁移的语义方法 |
| `test_portal_authentication` | 1 | 1 | 旧 recovery 属性 |
| `test_global_frontier_module_layout` | 2 | 2 | 历史行数上限已过时 |

## 运行注意

现有 Docker 工作区镜像包含旧源码。本机外层 `zrz_ws/docker/docker-compose.yml`
已改为只读挂载当前 sim2real 的完整 `src/lste_core`、`src/lste_topo_access` 和
`scripts`，下一次 compose 启动会使用新 mux、helper、launch 和配置。
其他电脑部署时也应使用完整源码挂载或重建镜像；仅挂载
`lste_topo_access/scripts` 不会更新 mux、新 helper、launch 和安装声明。
该外层 compose 文件不属于本仓库，未包含在本仓库推送中。
