# Slime 示例看护

CI 分别在单机四卡 Atlas A2 和 Atlas A3 上运行 GitHub 上游 `v0.4.0` 中的 Qwen2.5-0.5B 和 Qwen3.5-9B Fully Async 示例。GitCode 上的 `Ascend/slime-ascend` 提供昇腾运行时。两种机型共用安装流程，按芯片型号选用对应 Dockerfile 中的内核包和校验值。

手动触发 `slime-examples` 时，`target_ref` 留空由共享模板解析最新 release，当前为 `v0.4.0`。也可以显式指定 `v0.4.0` 复现这一版。清单检查和运行都检出共享模板解析出的 ref。定时触发目前关闭，启用后按共享模板现有逻辑监控 release。

CI 从目标 GitHub checkout 取原版脚本及其模型参数文件，在适配后的 Slime 目录保持原有相对位置。CI 准备模型、Megatron checkpoint 与 DAPO-Math-17K，通过脚本原有环境变量传入路径和卡数。Qwen2.5-0.5B 训练用一卡、rollout 用三卡；Qwen3.5-9B 训练和 rollout 各用两卡。上游脚本负责启动 Ray 并提交训练。

日志记录 GitHub 示例提交、GitCode 运行时提交及子模块基线。验收要求原脚本成功退出、Ray 注册四张 NPU、至少一轮 rollout 完成并保留样本，以及至少一步训练记录了梯度范数且所有记录值有限。零梯度步数写入日志，用于区分示例跑通和产生有效策略梯度。

## 添加用例

在 `examples_manifest.yaml` 登记上游脚本路径和 `profile`。在两个入口脚本末尾的 `case` 中把该 profile 分别接到对应函数：

- `scripts/setup_example.sh` 的 `setup_<profile>()` 安装该用例专用依赖，准备原版脚本、模型、数据和 checkpoint。A2 和 A3 用例可复用同文件的 `install_ascend_runtime()` 安装公共运行环境。
- `scripts/run_example.sh` 的 `run_<profile>()` 使用 setup 准备的文件，设置用例启动参数，执行上游原版脚本并验收结果。

当前 Qwen2.5-0.5B 和 Qwen3.5-9B Fully Async 的 profile 分别是 `qwen25_05b_fully_async` 和 `qwen35_9b_fully_async`。同一条清单配置通过 `a3_runner` 和 `a3_image` 生成独立的 A3 任务，每个任务执行对应的原版上游脚本并使用相同验收规则。
