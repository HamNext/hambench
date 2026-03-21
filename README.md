# HamBench

HamBench 是 HamNext 的统一编排入口。当前版本支持的对外工作流如下：

- 用户提交结构文件或结构目录
- HamBench 在 Slurm 上统一调度 `md -> prepare(OpenMX) -> infer(hamnet hot-infer) -> postprocess(hamkit)`
- 用户通过提交 `id` 或单个 `workflow id` 查询状态、停止、恢复

## Public CLI

6 个公共命令：

```bash
python -m hambench start
python -m hambench submit --config /abs/path/to/config.yaml
python -m hambench status --id <id>
python -m hambench stop --id <id>
python -m hambench resume --id <id>
python -m hambench purge
```

- `start`
  - 提交一个 `hambench_backend` Slurm 作业
  - backend 运行在 CPU 计算节点上，节点内拉起 Redis + Celery + HTTP service
  - `start` 会先自动执行一次运行时清理，再重新启动服务
- `submit --config`
  - 读取 YAML/JSON 配置
  - 将相对路径解析为绝对路径
  - 上传结构输入并创建一个统一提交
- `status --id`
  - 查询提交状态
  - `id` 可以是 `submission id`，也可以是单个 `workflow id`
- `stop --id`
  - 中断一个提交或单个 workflow
  - 已运行阶段会被标记为 `interrupted`，运行失败则会标记为 `failed`
- `resume --id`
  - 从中断点恢复一个提交或单个 workflow
- `purge`
  - 取消 backend、stage jobs、hot-infer 服务
  - 删除 `.hambench_runtime/`
  - 不删除 `results/`

## Public HTTP API

`start` 成功后会打印 backend URL。当前公共 HTTP 路径只有：

- `GET /ready`
- `POST /v1/submit`
- `GET /v1/status/<id>`
- `POST /v1/control/stop/<id>`
- `POST /v1/control/resume/<id>`

## Submit Config

提交配置接受下面 6 个 key：

```yaml
structures: /abs/path/to/POSCAR_or_structure_dir
model: /abs/path/to/model.hamnet.pt
out: /abs/path/to/results_dir
openmx_scf_max_iter: 100
openmx_ncpus: 8
molecular_dynamics: true
```

其中：

- 必填：
  - `structures`
  - `model`
  - `out`
- 选填：
  - `openmx_scf_max_iter`
  - `openmx_ncpus`
  - `molecular_dynamics`

约束如下：

- `structures` 指向结构文件，或包含结构文件的目录
- HamBench 前处理走 `结构 -> OpenMX` 路径
- `submit --config` 读取的文件是顶层 `config.yaml`；

## Workflow Behavior

### Single structure

如果 `structures` 指向单个结构文件：

- `molecular_dynamics: false`
  - 直接进入 `prepare -> infer -> postprocess`
- `molecular_dynamics: true`
  - 先做 MD 扩展，再把每个温度点作为一个独立 workflow 提交

### Structure directory

如果 `structures` 是目录：

- 目录内每个结构文件会展开成一个独立 workflow
- 即使 `molecular_dynamics: true`，也不会再做 MD 扩展

## Molecular Dynamics Defaults

当前 MD 内置默认值来自代码：

- 温度点：`250K ~ 349K`，共 `100` 个
- 步长：`2.0 fs`
- 步数：`500`
- seed base：`12345`

MD 只在“**恰好提交 1 个结构**”时生效；否则自动跳过。

输出目录会按温度展开，例如：

```text
results/
  POSCAR_250K/
  POSCAR_251K/
  ...
  POSCAR_349K/
```

## Runtime Layout

默认运行时目录：

```text
HamNext/.hambench_runtime/
```

常见内容：

- `config.yaml`：自动生成的 backend 内部配置
- `backend/server_info.json`：当前 backend 地址
- `backend/backend_state.json`：backend bundle 状态
- `state/workflow_state/`：workflow 快照
- `state/stage_state/jobs/`：stage job 快照
- `state/hot_infer/`：hot-infer 服务状态
- `log/`：backend / bundle 日志
- `redis/`：Redis 数据目录

`start` 开启一个新服务时会清空旧的 `.hambench_runtime/`，但不会删掉 `results/`。

## Scheduling Model

当前调度模型是：

- backend 固定运行在 Slurm CPU 节点
- MD / prepare / postprocess 走 CPU 分区
- infer 走 GPU 热启动服务
- 分区选择由服务端自动探测，不对外暴露配置入口

当前阶段资源默认值：

- `md`: `1 task x 4 CPU`
- `prepare`: `openmx_ncpus task x 1 CPU`
- `infer`: `1 task x (1 GPU + 1 CPU)`
- `postprocess`: `4 task x 1 CPU`

## Execution Assumptions

当前代码的实际执行假设如下：

- `python -m hambench ...` 使用的当前 Python 解释器，会被 backend、stage jobs、hot-infer 继续复用
- MD 阶段默认调用：
  - 外部 LAMMPS 二进制：`/data/home/hzshi/build-lammps-mace-kk/lmp`
  - 并先执行：`source /ssd/app/anaconda3/bin/activate deepmd`
- 后处理是通过 backend 当前 Python 解释器直接导入 `hamkit` 执行

因此，启动 HamBench 时应确保当前 Python 环境已经具备：

- `hambench`
- `hamnet`
- `hamkit`
- `pyatb` 相关编译文件

## Status Semantics

`status --id <submission_id>` 返回聚合后的提交视图，包含：

- `cases`
- `summary`
- 每个 workflow 的当前 `queue`
- 阶段结果与工件路径

单个 workflow 常见状态包括：

- `submitted_to_md`
- `md_completed`
- `submitted_to_prepare`
- `prepare_completed`
- `submitted_to_infer`
- `infer_completed`
- `submitted_to_postprocess`
- `completed`
- `failed`
- `interrupted`

## Results

每个 case 的结果目录通常包含：

- `md/`
- `openmx/`
- `graph_data/`
- `prediction_hamiltonian.npy`
- `hamiltonian_output.npz`
- `physics/`
- `physics_dft/`
- `comparison/`
- `SUCCESS.json` 或 `FAILURE.json`

如果同名输出目录已存在，workflow 会先清理旧内容，再写入新结果。
