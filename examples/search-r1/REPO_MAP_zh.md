# slime 仓库与一次训练的调用链

这份地图对应当前 checkout。先把 slime 看成三个协作部分：Ray 安排进程与 GPU；
SGLang 产生新轨迹；Megatron 用轨迹更新模型。所谓 Data Buffer 在代码里不是
一个单独的文件，而是数据源、rollout manager、batch builder 与传输层的组合。

## 目录地图

| 路径 | 职责 | 首先看什么 |
| --- | --- | --- |
| `train.py` | 训练驱动：取 rollout、训练、保存、同步权重 | `train()` |
| `scripts/` | 各模型与精度的启动参数；`scripts/models/` 定义模型结构参数 | 对应模型的 `.sh` |
| `examples/` | 具体任务的 agent loop、工具与 reward，不是训练内核 | `search-r1/`、`retool/`、`coding_agent_rl/` |
| `slime/utils/` | `arguments.py` 参数解析；`types.py` 的 `Sample`；tokenizer、mask、HTTP、DP 调度 | `arguments.py`、`types.py` |
| `slime/ray/` | Ray placement group、rollout manager、actor group、服务 owner 与恢复 | `placement_group.py`、`rollout.py`、`actor_group.py` |
| `slime/backends/sglang_utils/` | SGLang engine 部署、router、server 控制和外部 engine | `deployment.py`、`sglang_engine.py` |
| `slime/rollout/` | 默认 SGLang rollout，SFT、异步 rollout、reward hub、过滤器 | `sglang_rollout.py`、`sft_rollout.py` |
| `slime/data/` | prompt 数据源、组内样本、奖励处理、训练批次、队列与传输 | `data_source.py`、`batch_builder.py`、`transport.py` |
| `slime/backends/megatron_utils/` | 模型初始化、logp、advantage/loss、反传、checkpoint、权重同步 | `actor.py`、`loss.py`、`model.py`、`update_weight/` |
| `slime/agent/` | 外部 Agent 协议 adapter、harness、轨迹切段与沙盒接口 | `adapters/`、`trajectory.py` |
| `slime/observability/` | rollout/train 数据导出、指标、计时和 trace | `rollout_data_utils.py`、`train_data_utils.py` |
| `slime_plugins/` | 可选模型及 rollout buffer 扩展 | 各子目录 README |
| `docs/`、`tests/`、`docker/`、`tools/` | 文档、验证、镜像与模型转换工具 | 按当前问题进入 |

## Search-R1：一条完整同步 RL 调用链

1. `examples/search-r1/run_qwen3_4B.sh` 组装参数，用 Ray 提交 `train.py`。
   它选择同题八候选、GRPO、`generate_with_search.generate` 和 `reward_func`。
2. `train.py:102` 解析参数后创建 `RolloutManager`；
   `slime/ray/placement_group.py` 分配 actor/rollout GPU 并启动 worker；
   `slime/backends/sglang_utils/` 管理推理引擎。
3. `train.py:51` 调 `RolloutManager.generate`；`slime/data/data_source.py`
   读取 prompt，并按 `n_samples_per_prompt` 复制成同题组，给每个候选分配
   `group_index` 和 `index`。
4. `slime/rollout/sglang_rollout.py:492` 并发请求；`:339` 动态导入自定义
   `generate`；`examples/search-r1/generate_with_search.py:145` 在模型生成、
   `<search>`、工具 `<information>` 与下一轮生成之间循环。模型 token 的
   mask=1，工具观察的 mask=0；实际采样 token ID 和 logp 保持对齐。
5. `sglang_rollout.py:378` 通过 `slime/rollout/rm_hub/__init__.py` 调自定义
   reward；Search-R1 的评分检查格式与最终答案。通过筛选后，将整组样本交回
   rollout manager。
6. `slime/ray/rollout.py:385` 调 `BatchBuilder.convert`；
   `slime/data/batch_builder.py:207` 对同题 reward 做组内处理，`:256`
   转成 tokens、response_lengths、loss_masks、rewards 与 rollout_ids，并分给
   data-parallel rank。raw reward 与训练用的组内 reward 是两个字段。
7. `train.py:67` 调 `RayTrainGroup.async_train`；
   `slime/backends/megatron_utils/actor.py:450` 计算 actor/reference logp，
   `loss.py:725` 计算 advantage，`model.py:705` 执行 optimizer.step。
8. `train.py:89` 通过 `actor.py:629` 将新权重同步给 SGLang；下一批 rollout
   使用更新后的策略。可选 checkpoint 由 `slime/data/checkpoint.py` 处理。

这是同步路径。`examples/fully_async/` 与 `slime/rollout/fully_async_rollout.py`
会让生成和训练重叠，因此还需要检查样本对应的策略版本与滞后程度。

## SFT 路径与 RL 路径的分叉

`examples/retool/retool_qwen3_4b_sft.sh` 改用
`slime.rollout.sft_rollout.generate_rollout`。数据源读取已有 `messages`，
`slime/utils/mask_utils.py` 按消息角色标记监督目标；SFT rollout 不调用
SGLang 生成新回答，设置 `reward=0`，脚本选择 `sft_loss` 并关闭 advantage 计算。
之后仍复用批次转换与 Megatron 训练路径。

## 本机可直接运行的三组观察命令

从仓库根目录执行。以下 demo 不下载模型，也不修改训练权重：

```bash
cd /Users/edy/Documents/GitHub/slime
/Users/edy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 examples/search-r1/debug_trace.py
/Users/edy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 examples/search-r1/debug_compare.py --mode retool
/Users/edy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 examples/search-r1/debug_compare.py --mode sft
```

第一条观察 Search-R1 的模型/工具 mask 和 reward；第二条观察 ReTool
`<tool_call>` JSON 被解析为代码动作，并被包装成 `<interpreter>` 观察；
第三条观察已存在的 SFT `messages` 如何得到响应 mask。各 demo 使用真实示例
函数，但服务、代码执行或 tokenizer 是模拟的；输出不是实际模型训练结果。

想看源码断点可用 Python 内置 `pdb`：

```bash
/Users/edy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 -m pdb examples/search-r1/debug_compare.py --mode retool
```

在 `(Pdb)` 输入
`b /Users/edy/Documents/GitHub/slime/examples/retool/generate_with_retool.py:101`、
`c`、`p prediction`；SFT 则用 `--mode sft`，在
`/Users/edy/Documents/GitHub/slime/slime/rollout/sft_rollout.py:48` 停下。
先查看 `messages`，执行 `n` 后查看 `token_ids` 和 `loss_mask`。
不同 worker 进程需要分别 attach，单个本地 `pdb` 只能调试
上述轻量练习。

真实 GPU rollout 可加入 `--save-debug-rollout-data /path/data_{rollout_id}.pt`
保存原始轨迹，加入 `--save-debug-train-data /path/train_{rollout_id}.pt`
保存训练张量；字段与关联方式见 `docs/zh/developer_guide/debug.md`。
共用节点上不要原样启动 Search-R1 或 ReTool 示例脚本，它们含全局
`pkill -9 python` / `ray stop` 并写死 8 GPU、模型与数据路径。
