# examples-check 与清单编写

上游新增示例后，已有的看护任务仍可能全部通过，因为运行工作流只执行清单中登记的 `supported` 条目。`examples-check` 定期将上游文件与本仓库的 `projects/<project>/examples_manifest.yaml` 比对，帮助维护者发现尚未登记的入口。

下面以单卡训练、双卡分布式训练和评估为例。第 2 至 4 节的 YAML 片段可以依次合并成一份清单。

## 1. 如何发现遗漏的示例

[`examples-check.yml`](../.github/workflows/examples-check.yml) 每天运行一次，也支持手动触发。它调用 [`examples_check.py`](../scripts/examples_check.py)，从 `.github/workflows/` 中找出调用 [`examples-template.yml`](../.github/workflows/examples-template.yml) 的项目工作流，按 `with.project` 定位清单。整个过程无需 NPU。

扫描哪个仓库、使用哪个版本，取决于示例存放的位置。

- **示例与源码同仓**时，扫描 `upstream_repo` 的最新 release。查询返回 404 时，扫描工作流配置的 `default_branch`，默认为 `main`。
- **示例单独成仓**时，在工作流中配置 `examples_repo`，扫描器会读取该仓库的默认分支。

扫描器根据 `scan` 规则筛选上游文件，与 `supported` 中的上游路径和 `unsupported` 中的路径比对。`source: project` 表示本仓库提供的用例，不参与上游路径比对。

```mermaid
flowchart TD
    tree["上游文件列表"] --> filter["在 root 下按 include_extensions 递归筛选"]
    filter --> union["合并去重"]
    paths["scan.paths 指定的文件"] --> union
    union --> scan["排除 scan.exclude 中的文件和目录"]
    scan --> compare["比对路径覆盖关系"]
    supported["supported 中的上游路径"] --> compare
    unsupported["unsupported 中的路径"] --> compare
    compare --> missing["扫描到但未登记的文件 missing_paths"]
    compare --> unmatched["已登记但未匹配的路径 unmatched_paths"]
```

例如，上游新增了一个符合扫描规则的训练脚本，清单里却没有对应记录，检查结果就会列出这个路径。维护者需要阅读上游说明和脚本，判断它是否代表独立用例，再决定如何登记。**扫描到的文件不会自动加入运行任务。**

## 2. 配置扫描范围

假设上游提供了两个训练入口。`examples/train.py` 可以直接启动单卡训练，`examples/run_distributed.sh` 则使用分布式启动器调用同一个训练程序。要分别验证这两种用法，扫描范围就需要同时包含 `.py` 和 `.sh` 文件。

同一目录中还有评估脚本 `evaluate.py`、辅助模块 `utils.py` 和只能在指定 GPU 上运行的启动器 `run_gpu_only.sh`。将后两者列入 `scan.exclude`，保留训练和评估入口。

```yaml
version: v1.0.0

scan:
  root: examples
  include_extensions: ['.py', '.sh']
  exclude:
    # 启动器只能在指定的 GPU 硬件上运行。
    - examples/run_gpu_only.sh
    # 供训练脚本引用的辅助模块。
    - examples/utils.py
```

示例中的 `version` 记录整理清单时的上游版本，不会锁定扫描或运行版本。以下路径均相对于**存放示例的仓库根目录**填写。

| 字段 | 填写方式 |
| --- | --- |
| `scan.root` | 一个目录或目录列表，如 `[examples, tutorials]`。用 `''` 表示仓库根目录。 |
| `scan.include_extensions` | 配置 `root` 时必填。根据上游的实际入口列全文件后缀，匹配时区分大小写。 |
| `scan.paths` | 补充未被上述规则覆盖的具体文件，如 `[scripts/run_demo.sh]`。仅填写 `paths` 时，检查范围限于列出的文件。 |
| `scan.exclude` | 排除辅助模块、非独立入口或受硬性限制无法执行的示例。可填写文件或目录，不支持通配符。 |

扫描器将目录扫描结果与 `scan.paths` 中的文件合并去重，再排除 `scan.exclude` 覆盖的路径。

优先按文件登记独立入口。扫描器允许用目录覆盖其下的所有文件。如果把整个目录登记或排除，上游在该目录下新增的示例就可能不会被报告为遗漏。

## 3. 登记需要运行的示例

扫描范围内的每个示例都需要在 `supported` 或 `unsupported` 中登记。新接入的示例先放入 `supported`，在 `projects/<project>/scripts/` 下补齐 `setup_example.sh` 和 `run_example.sh` 的对应逻辑，再根据实测结果调整分类。

下面将单卡和双卡训练分别登记，双卡训练还增加了 A3 验证。建议在每个 `path` 上方用一句话说明用途。接入时按实际环境选择 runner 标签和镜像。

```yaml
supported:
  # 单卡训练。
  - path: examples/train.py
    profile: train_single
    runner: linux-aarch64-a2-1
    image: swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.12
    timeout_minutes: 60

  # 双卡分布式训练。
  - path: examples/run_distributed.sh
    profile: train_distributed
    runner: linux-aarch64-a2-2
    image: swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.12
    a3_runner: linux-aarch64-a3-800i-2
    a3_image: swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-a3-ubuntu22.04-py3.12
    timeout_minutes: 180
```

下表列出了 `supported` 条目可用的字段。前五项是运行一个 A2 任务所需的基本配置。

| 字段 | 要求 | 作用 |
| --- | --- | --- |
| `path` | 必填 | 标识示例并用于路径校验。默认相对于示例仓库根目录。 |
| `profile` | 必填 | 项目脚本识别的配置名，用来选择环境准备和运行逻辑。 |
| `runner` | 必填 | 指定执行任务的 A2 机器标签，根据需要的卡数选择。 |
| `image` | 必填 | 指定 A2 任务的容器镜像。 |
| `timeout_minutes` | 必填 | 限制单个任务的总时长，包含环境准备和示例运行。 |
| `a3_runner`、`a3_image` | 可选，成对填写 | 保留 A2 任务，同时增加 A3 验证。 |
| `source` | 可选 | 默认 `upstream`。设为 `project` 时，路径相对于 `projects/<project>/`，该条目参与运行，但不计入上游路径覆盖。 |
| `exec`、`launcher`、`overlay_args` | 可选 | 分别传递执行入口、启动方式和参数列表，由项目脚本解释。`overlay_args` 中的每一项都应为非空字符串。 |
| `npu_devices` | 可选 | 设置 `ASCEND_RT_VISIBLE_DEVICES`，指定任务可见的 NPU 设备。 |

运行前，公共模板调用 [`check_supported_entries.py`](../scripts/check_supported_entries.py) 校验 `supported` 的路径和调度字段，并生成运行矩阵。为已有用例增加 A3 验证时，在原条目中补齐 `a3_runner` 和 `a3_image` 即可，无需重复登记或新建工作流。只填写其中一个字段或填写空值都会导致校验失败。A3 沿用同一条目的 `path`、`profile` 和超时时间等配置，任务名带有 `[a3]` 标记。

A2 和 A3 可以申请不同卡数。项目脚本需要按实际资源设置启动进程数，并检查可见设备是否满足要求。

## 4. 登记实测未通过的示例

对于理论上可以在昇腾上运行、经过适配和实测仍未跑通的示例，在 `unsupported` 中填写路径，并用注释简述原因。

```yaml
unsupported:
  # 评估阶段的算子在当前 NPU 环境中报错。
  - examples/evaluate.py
```

同一上游路径只归入 `scan.exclude`、`supported`、`unsupported` 中的一类。`supported` 允许同一路径使用不同运行配置，`unsupported` 和 `scan.exclude` 各自不能重复登记路径。

上述分类用于接入时确定看护范围。**已通过的用例发生回归时，保留在 `supported` 中继续跟踪。** 镜像拉取失败、下载限流或机器资源不足时，先排查运行环境，保留原分类。

## 5. 检查清单是否覆盖完整

在 GitHub Actions 的 `examples-check` 运行摘要中查看检查结果。要定位具体路径，可下载 `examples-check-<run_id>` 中的 `result.json`，在 `projects` 数组中查找项目明细。

本地检查时，先确认项目工作流已调用公共模板，且 `with.project` 与 `projects/` 下的目录名一致。安装 PyYAML 后，在本仓库根目录运行以下命令。脚本会联网检查所有已接入项目，可通过环境变量 `GH_TOKEN` 提供 GitHub API 访问令牌。

```bash
python3 scripts/examples_check.py --output /tmp/examples-check.json
```

在本例中，排除辅助模块和专用启动器后，两个训练入口由 `supported` 覆盖，评估入口由 `unsupported` 覆盖。为双卡训练增加 A3 任务不会增加登记路径数。

检查依据是路径覆盖关系，扫描文件数和登记路径数可以不同。遇到差异时，先核对 `scan_repo` 和 `target_ref`，再查看对应字段。

| 结果 | 如何处理 |
| --- | --- |
| `missing_paths` 非空 | 扫描到的文件尚未被清单覆盖，项目检查失败。逐项确认用途并补充分类。 |
| `unmatched_paths` 非空 | 已登记的路径未匹配到扫描文件。该项单独出现不会导致失败，需检查文件是否改名、删除或遗漏了扫描后缀。 |
| `status` 为 `error` | 根据 `detail` 排查清单配置、仓库访问或路径错误。 |

项目状态为 `failed` 或 `error` 时，本轮覆盖检查失败。即使 `missing_paths` 为空，也要对照上游目录确认扫描范围。例如，如果 `include_extensions` 漏掉了 `.sh`，目录扫描就无法发现新增的 Shell 入口。
