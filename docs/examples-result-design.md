# Example 看护结果汇总、发布与缓存设计

## 1. 背景

一个项目的一次看护可能包含几十个示例，同一个示例还可能分别在 A2 和 A3 上运行。逐条明细便于定位失败，但看板需要知道整轮验证了哪个版本、每种硬件有多少任务通过，以及这些统计是否来自本轮实跑。

定时看护还有一种常见情况。上游版本和看护配置都没有变化，上一轮已经全部通过。如果每次都重跑，会重复占用 NPU。如果直接结束，又会让看板无法区分“沿用上次成功结果”和“本轮没有取得结果”。

因此，[公共工作流](../.github/workflows/examples-template.yml) 将任务明细和项目汇总分开发布。实跑时按计划逐条核对结果，命中缓存时沿用上次成功的分硬件统计。两种路径都生成本轮的项目汇总，通过 `reason` 标明统计来源。

## 2. 总体设计

`monitor` 先确定本轮的被测版本和运行原因。需要实跑时，`manifest-check` 根据清单生成任务计划，`publish-results` 在运行结束后发布明细。汇总任务 `summarize-results` 根据本轮情况选用新明细、缓存统计，或将统计标为不可用。

```mermaid
flowchart TD
    start["monitor 确定被测版本"] --> decision{"本轮如何处理"}
    decision -->|需要实跑| plan["校验清单并生成发布矩阵"]
    plan -->|有任务| run["执行计划内任务并发布明细"]
    plan -->|空计划| count
    run --> count["按发布矩阵逐条核对并统计"]
    decision -->|命中缓存| reuse["读取上次成功的分硬件统计"]
    decision -->|无法确定版本| unavailable["统计不可用，machines 为 null"]
    plan -->|校验失败| unavailable
    count --> result["生成本轮 result.json"]
    reuse --> result
    unavailable --> result
    result --> write{"定时触发且决定实跑？"}
    write -->|是| state["保存本轮状态，成功时保存统计"]
    state --> upload["上传项目汇总"]
    write -->|否| upload
    upload --> status["按汇总结论报告成败"]
```

### 2.1 确定被测版本

工作流把被测仓库和本轮选择的版本分别记为 `target_repo` 和 `target_ref`。后续检出源码、生成明细、核对结果都使用这两个值。`trigger` 区分手动运行（`workflow_dispatch`）和定时看护（`schedule`）。两者对版本查询失败的处理不同。

| 触发方式 | 如何确定 `target_ref` | 对本轮的影响 |
| --- | --- | --- |
| 手动指定版本 | 直接使用传入的分支、标签或提交 SHA | `reason=manual`，运行全量任务，不读写定时状态 |
| 手动未指定版本 | 查询 `upstream_repo` 的最新 release，取 `tag_name`。未取得标签时使用配置的默认分支名 | 同样按 `manual` 处理 |
| 定时触发 | 查询 `releases/latest`，优先取 `tag_name`。仅在返回 404 时查询 `commits/<default_branch>`，取最新提交 SHA | 用标签或 SHA 与上次状态比较，决定是否实跑 |
| 定时触发且无法确定版本 | 例如 release 查询返回 403，或回退查询未取得 SHA | `reason=monitor-error`，不分配 NPU，不改写上次状态，汇总报告失败 |

`target_repo` 默认取 `upstream_repo`。手动运行可以覆盖被测仓库。如果只覆盖仓库而留空 `target_ref`，工作流仍从 `upstream_repo` 查询最新 release。

`target_ref` 记录的是工作流选定的引用。若它是分支名，不能据此还原当时检出的确切提交。示例单独存放在 `examples_repo` 时，该仓库跟随自身默认分支，其提交不参与主仓库版本比较。

### 2.2 判断是否可以复用结果

定时看护通过 GitHub Actions Cache 按项目恢复 `.monitor-state/`。缓存键为 `examples-monitor-state-<project>_<run_id>`。工作流按项目前缀查找最近保存的状态，并校验命中的键是否属于当前项目。

恢复的状态包含两部分。

| 文件 | 保存内容 | 用途 |
| --- | --- | --- |
| `.monitor-state/.monitor` | `last_release_tag`、`release_outcome`、`last_workflow_files_hash` | 比较被测版本、上次结论和看护文件摘要。`last_release_tag` 也可以保存提交 SHA。 |
| `.monitor-state/machines.json` | 最近一次成功实跑的 `a2`、`a3` 统计 | 通过校验后作为本轮汇总的 `machines` |

版本相同也可能需要重新运行。例如，维护者增加了 A3 验证，旧统计就无法反映新的任务数。为此，工作流对项目目录、项目工作流、公共模板、清单校验脚本、明细生成脚本和结果 schema 的 Git 文件树条目计算 SHA-256 摘要。

取得目标版本后，`monitor` 按表中顺序选择第一个满足的条件。只有最后一行可以复用统计。

| 条件 | `reason` | 本轮动作 |
| --- | --- | --- |
| 首次运行、没有可用的历史版本或版本变化 | `release` / `head` | 按新标签或提交 SHA 实跑 |
| 版本相同，上次结论为失败 | `release-retry` / `head-retry` | 重跑全量任务 |
| 看护文件摘要变化 | `workflow-files` | 按当前配置实跑 |
| 缺少成功结论，或统计文件缺失、无效 | `cache-miss` | 实跑以重新建立统计 |
| 版本和摘要相同，上次成功且统计有效 | `cached` | 跳过清单校验、NPU 任务和明细发布，直接生成汇总 |

有效的缓存统计只有 `a2` 和 `a3` 两项。每项只包含 `total`、`success`、`failed` 三个非负整数，且 `failed = 0`、`success = total`。没有安排任务的硬件以三个零表示。

## 3. 从任务明细得到项目统计

### 3.1 确定应该收到哪些结果

如果直接统计下载到的文件，丢失一份失败明细就可能把整轮误报为全部通过。因此，汇总以运行前生成的发布矩阵 `publish_matrix` 为准。它列出了应该收到的每份明细，先排列全部 A2 任务，再追加配置了 A3 的任务。

假设清单中有单卡训练和双卡训练两个示例，只有双卡训练增加了 A3 验证。[`check_supported_entries.py`](../scripts/check_supported_entries.py) 会生成以下三个发布条目。索引从 0 开始，与任务完成的先后顺序无关。

| 发布索引 | 示例路径 | 硬件 | 本轮收到的明细 |
| --- | --- | --- | --- |
| 0 | `examples/train.py` | A2 | 成功 |
| 1 | `examples/run_distributed.sh` | A2 | 成功 |
| 2 | `examples/run_distributed.sh` | A3 | 缺失 |

### 3.2 发布并核对明细

NPU 任务结束后，`publish-results` 在 GitHub 托管的 runner 上按发布矩阵启动任务。即使部分示例失败，发布阶段仍会尝试收集结果。

1. [`write_example_result.py`](../scripts/write_example_result.py) 通过 GitHub Jobs API 在本次运行中按任务显示名查找执行结论。保留 `success` 和 `cancelled`，其余非空结论记为 `failure`。查不到已完成任务的结论时，明细生成失败。
2. 发布任务将执行结论写入 `job_status`，连同被测版本、示例路径、镜像和硬件等信息生成 `result.json`。按[明细 schema](../schemas/result.schema.json) 校验后，尝试上传名为 `<project>-examples-<run_id>-<job_index>` 的 artifact。
3. `summarize-results` 下载本轮明细，按发布索引在对应的 artifact 目录中查找 `result.json`，逐项核对 `trigger`、`target_repo`、`target_ref`、`path`、`image`、`source` 和 `machine_type`。

每个计划内条目都让对应硬件的 `total` 加一。只有上述字段与预期一致且 `job_status=success` 时，`success` 才加一。其余情况都计入 `failed`，包括任务取消、文件缺失、JSON 无法解析或字段不匹配。因此，`failed` 表示未能确认成功的任务数，其中也可能包含发布和下载故障。

### 3.3 生成整轮结论

沿用上面的例子，A3 明细缺失时仍计入一个计划任务。下面是定时看护首次检测到新版本时生成的项目汇总示例。

```json
{
  "project": "<project>",
  "trigger": "schedule",
  "target_repo": "<owner>/<repo>",
  "target_ref": "v1.0.0",
  "reason": "release",
  "machines": {
    "a2": { "total": 2, "success": 2, "failed": 0 },
    "a3": { "total": 1, "success": 0, "failed": 1 }
  },
  "workflow_status": "failure"
}
```

`workflow_status` 取 `success` 或 `failure`。只要满足下列任一条件，整轮就判为 `failure`。

- 监控、清单校验、明细发布或下载环节出现失败或取消。
- 无法确定任务计划且没有可复用的统计，此时 `machines` 为 `null`。
- A2 或 A3 的 `failed` 大于零。

如果清单校验通过且 `supported` 为空，两种硬件的计数均为零，表示本轮没有计划任务。`machines` 为 `null` 则表示无法取得统计，不能按零任务处理。

## 4. 发布汇总并驱动下一轮看护

### 4.1 状态回写与发布顺序

汇总任务生成 `result.json` 后，先判断是否需要回写定时状态。只有定时触发（`trigger=schedule`）且决定实跑（`need_to_run=true`）时，才会写入版本、文件摘要和本轮结论。成功时同时保存 `machines.json`，失败时记录失败结论，让下一轮对同一版本重试。即使恢复目录里还留有旧的成功统计，失败结论也会阻止复用。

随后，只要工作流未取消且汇总生成步骤成功，就尝试上传 `<project>-examples-result-<timestamp>`，其中包含一份项目级 `result.json`。时间戳使用 UTC−8 的 `YYYYMMDDHHMM` 格式。汇总结论为失败时，工作流先上传结果，再让最后的检查步骤返回失败，便于从失败的运行中取得诊断信息。

`workflow_status` 反映计算汇总时已知的状态。缓存保存和汇总上传发生在它之后，这些步骤仍可能失败。若看板没有收到汇总，需结合 GitHub Actions 最终状态和上传日志排查。

### 4.2 同一版本连续三轮的结果

假设上例中导致 A3 明细缺失的故障已经恢复，上游版本和看护文件保持不变。接下来的运行会经历从失败重试到复用成功结果的过程。

| 轮次 | `reason` | 本轮执行和发布 | 下轮依据 |
| --- | --- | --- | --- |
| 第一轮 | `release` | 计划 3 个任务，只收到 2 份有效明细。发布失败汇总。 | 保存失败结论 |
| 第二轮 | `release-retry` | 重新执行全部 3 个任务，明细均成功。发布成功汇总。 | 保存成功结论和两种硬件的统计 |
| 第三轮 | `cached` | 沿用第二轮的统计，只发布本轮汇总。 | 保留第二轮保存的状态 |

看板按本次运行的 `run_id` 查找项目汇总，先读 `reason`，再读 `workflow_status` 和 `machines`。第三轮仍显示 A2 通过 2 个、A3 通过 1 个，但本轮没有新增 NPU 执行。统计实际执行次数时应排除 `cached`，统计通过率时应将零任务和统计不可用分开处理。
