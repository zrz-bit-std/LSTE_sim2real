# LSTE 补丁追加同步：LOCKED 近距完成与 B2 释放 ACK（2026-12-03）

## 来源

LSTE `debug` 在 `6d4f21b` 之后有两个已在 env06 验证、但当时未提交的修复。
本次先提交并推送 LSTE，再把同一补丁同步到 sim2real。

| LSTE 提交 | 内容 | 涉及文件 |
| --- | --- | --- |
| `9dde959` | 终态支持的 bridge 刷新同步到 route-keyed 释放 ACK 表（B2 提前结束观望） | `global_frontier_event_callbacks.py` |
| `00763c5` | 已 LOCKED 且近距的目标可从安全视点完成（保留新帧投票与保持时间） | `goal_manager_goal_arbitration.py` |

同步基线：sim2real `b95925b`。两份补丁在 sim2real 上 `git apply --check`
干净通过，无参数或场景特化改动；world、任务、出生点、地图边界、速度档位
与 0.35 m 到点容差均未变。

## 行为说明

1. `_sync_matching_bridge_transaction` 现在把已通过身份比对的语义事务号同步到
   权威的 `pending_controller_lease_releases[route_id]`，而不只是更新活动合同和
   兼容诊断副本。ACK 仍须精确匹配路线、动作代次、生命周期、图事务、
   map/origin/projection 版本和路线种类；过期编号不会回退，也不会关闭更新后的
   释放等待。
2. `maybe_publish_task_done` 在 `TARGET_DONE_REQUIRE_APPROACH_TERMINAL=false` 时，
   允许 `current_state == LOCKED` 且带 close evidence 的同轨迹从原地完成。
   近距新帧投票、分数/框大小阈值、同轨迹校验、新负帧清零和保持时间全部保留；
   导航几何与 track 提升条件不变。

## 验证

在 `lste/ws:20261130` 临时容器中，以只读方式挂载 `src/`，使用镜像内 ROS Noetic：

```bash
cd src/lste_topo_access/test
python3 -m unittest test_target_close_gate test_controller_lease_release_ack
# Ran 20 tests ... OK
```

全量 `src/lste_topo_access/test` 回归 2129 项：补丁前后失败/错误集合完全一致
（17 failures、140 errors 均为该只读挂载缺 `scripts/tools` 工具模块造成的既存
环境问题），本次改动未引入新失败。

未启动 Gazebo。行为层面的验证依据仍是 LSTE 侧 env06 campaign
`20261202_235138_env06_5success_b2sync`（第 2–4 轮连续 `task_done=true`）；
sim2real 需要新的 real_lab 多轮 campaign 才能确认。
