# slime / Search-R1 调试路线

## 先跑本地可重复练习

在 VS Code 打开本仓库，安装 Python 与 Python Debugger 扩展，选择调试配置
`Search-R1: step through generate and reward (mock services)`，按 F5。
该配置进入 `debug_trace.py` 后立即暂停。建议在以下源文件行设置断点：

若扩展尚未安装，可先在 VS Code 集成终端直接用 Python 自带的 `pdb`：

```bash
/Users/edy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 -m pdb examples/search-r1/debug_trace.py
```

在 `(Pdb)` 提示符依次输入 `b /Users/edy/Documents/GitHub/slime/examples/search-r1/generate_with_search.py:219`、
`c`、`p len(cur_response_token_ids)`、`n`、`p set(loss_mask)`。再输入
`b /Users/edy/Documents/GitHub/slime/examples/search-r1/generate_with_search.py:243`、`c`、`p len(obs_tokens_ids)`、
`n`、`p (loss_mask.count(1), loss_mask.count(0))`。`q` 退出。

| 文件与行 | 观察什么 |
| --- | --- |
| `generate_with_search.py:145` | 输入 `sample.prompt`、`sample.label`、`sampling_params` |
| `generate_with_search.py:192` | 发给 SGLang 的 `payload`，其中 `text=prompt+response` |
| `generate_with_search.py:219` | 真实模型 token IDs 对应 `loss_mask=1` |
| `generate_with_search.py:235` | `<search>` 触发 `execute_predictions()` |
| `generate_with_search.py:243` | 检索观察 token IDs 对应 `loss_mask=0` |
| `generate_with_search.py:259` | 检查 `len(tokens)-response_length`、mask、logp 是否对齐 |
| `generate_with_search.py:277` | `reward_func` 调用格式与 exact-match 评分 |

本地命令：

```bash
/Users/edy/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 examples/search-r1/debug_trace.py
```

脚本仅模拟 `/generate` 和检索服务，并用轻量对象替代依赖 CUDA 的 slime 导入。
`generate_with_search.generate`、`reward_func` 和 `qa_em_format.compute_score_em`
运行的是仓库里的真实函数。字符级 tokenizer 只用于看清 mask 边界，不代表 Qwen
的真实 token ID，也不证明训练可运行。

## 完整 RL 链路与远端断点

1. `run_qwen3_4B.sh:120-121` 注册自定义 `generate` 与 `reward_func`；
   `--n-samples-per-prompt 8` 为一个题目生成八条候选，`--advantage-estimator grpo`
   选择组内比较。
2. `train.py:51` 请求 `rollout_manager.generate`；`sglang_rollout.py:339`
   动态加载 `generate`；`generate_with_search.py:192` 向 SGLang 发请求；
   `:235` 执行搜索工具；`sglang_rollout.py:378` 计算 reward。
3. `slime/ray/rollout.py:385` 调用 `BatchBuilder.convert`；
   `slime/data/batch_builder.py:207` 以同题组的 rollout reward 做中心化及
   可选标准差归一化，`:256` 转成 tokens、response_lengths、loss_masks、rewards。
4. `train.py:67` 发起 actor 训练；`slime/backends/megatron_utils/actor.py:450`
   计算 log probabilities，`:525` 调 `compute_advantages_and_returns`；
   `loss.py:725` 将组内相对 reward 映射成 response token 的优势量；
   `model.py:705` 执行 `optimizer.step()`。
5. `train.py:89` 更新推理侧权重；`actor.py:629` 和
   `update_weight_from_distributed.py:103` 是分布式同步的进一步断点。

Ray 的 rollout manager、Megatron actor 与 SGLang 是不同进程；仅在 `train.py`
放一个本地断点不会自动停在远程 actor。远端应对目标进程分别 attach debugpy，
或先用 slime 的 `--save-debug-rollout-data` 与 `--save-debug-train-data` 导出同一
rollout 的样本和训练张量再分析。具体字段见 `docs/zh/developer_guide/debug.md`。

**不要直接运行示例 shell 脚本在共用节点上调试。** 其开头会 `pkill -9 python`
并停止 Ray，还硬编码了 8 GPU 与 `/root` 路径；需要先复制脚本、去掉清理命令、
缩短上下文与 rollout 数并核对显存及 CUDA kernel 兼容性。

## SFT 对照

`examples/retool/retool_qwen3_4b_sft.sh` 指向
`slime.rollout.sft_rollout.generate_rollout`，从 Parquet 的 `messages` 读取现成
示范；`sft_rollout.py:48` 根据角色生成 token 与 mask，`:59` 留下 response
部分的 mask。脚本指定 `sft_loss`、关闭 advantage 计算，且设置
`--debug-train-only`。SFT 样本的监督信号是示范 assistant token；Search-R1 RL
样本则须由当前策略在线采样，再保留工具观察与 reward、logp、组索引，供 GRPO
计算相对优势。两者都训练模型输出 token，但反馈来源不同。
