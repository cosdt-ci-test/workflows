# Slime 示例看护

CI 在单机四卡 Atlas A2 上运行 GitHub 上游 `v0.4.0` 中的 Qwen2.5-0.5B Fully Async 示例。GitCode 上的 `Ascend/slime-ascend` 提供昇腾运行时。CI 使用固定提交的安装脚本，按该仓的 A2 Dockerfile 选用 910B 内核包并跳过 Sunabako。

手动触发 `slime-examples` 时，`target_ref` 留空由共享模板解析最新 release，当前为 `v0.4.0`。也可以显式指定 `v0.4.0` 复现这一版。清单检查和运行都检出共享模板解析出的 ref。定时触发目前关闭，启用后按共享模板现有逻辑监控 release。

CI 从目标 GitHub checkout 取原版脚本及其模型参数文件，在适配后的 Slime 目录保持原有相对位置。CI 准备 Qwen2.5-0.5B-Instruct、Megatron checkpoint 与 DAPO-Math-17K，通过脚本原有环境变量传入路径和卡数，训练用一卡，rollout 用三卡。上游脚本负责启动 Ray 并提交训练。

日志记录 GitHub 示例提交、GitCode 运行时提交及子模块基线。通过条件包括原脚本成功退出、Ray 注册四张 NPU、至少一个真实 rollout 完成且保留样本，以及训练日志中出现有限且大于零的梯度范数。
