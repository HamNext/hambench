# HamBench

HamBench 是 HamNext 的统一编排入口。当前公开有两类提交模式：

- `predict`
- `train`

两类提交都支持两种输入来源：

- `input_source: structure`
  - 用户提供结构文件或结构目录
  - `prepare` 会自动生成 OpenMX 输入、运行 OpenMX、再生成标准 `graph_data.npz`
- `input_source: openmx_dft`
  - 用户提供已经完成 OpenMX DFT 的目录树
  - 每个 case 目录必须直接包含 `POSCAR`、`openmx.dat`、`overlap.scfout` 和一个非 `overlap.scfout` 的 `*.scfout`
  - `prepare` 会跳过 OpenMX 求解，只复用现成输出并生成标准 `graph_data.npz`

## Public CLI

公共 CLI 有 6 个子命令；其中 `status` 有 3 种常用用法：

```bash
python -m hambench start
python -m hambench submit --config /abs/path/to/config.yaml
python -m hambench status
python -m hambench status --sub_id <submission_id>
python -m hambench status --job_id <job_id>
python -m hambench stop --id <submission_or_job_id>
python -m hambench resume --id <submission_or_job_id>
python -m hambench purge
```

说明：

- `start`
  - 提交一个 `hambench_backend` Slurm 作业
  - backend 运行在 CPU 计算节点上，节点内拉起 Redis + Celery + HTTP service
  - `start` 会先自动清理旧的运行时目录，再重新启动服务
  - 如果更新了 Hambench 代码，尤其是公开 schema 或 orchestrator 逻辑，必须重新执行 `purge` + `start`
- `submit --config`
  - 读取 YAML/JSON 配置
  - 将相对路径按配置文件所在目录解析为绝对路径
  - 上传结构输入并创建一个统一提交
- `status`
  - 不带参数时，列出当前所有仍在运行中的 submission
- `status --sub_id`
  - 查询一个 submission 的聚合状态
- `status --job_id`
  - 查询一个单独 case workflow 的状态
- `stop --id`
  - 中断一个 submission 或单个 job
- `resume --id`
  - 恢复一个被中断的 submission 或单个 job
- `purge`
  - 取消 backend、stage jobs、hot-infer 服务
  - 删除 `.hambench_runtime/`
  - 不删除 `results/`

## Public HTTP API

`start` 成功后会打印 backend URL。当前公共 HTTP 路径有：

- `GET /ready`
- `POST /v1/submit`
- `GET /v1/status`
- `GET /v1/status/<id>`
- `POST /v1/control/stop/<id>`
- `POST /v1/control/resume/<id>`

语义：

- `GET /ready`
  - backend 存活与就绪检查
- `GET /v1/status`
  - 列出仍在运行中的 submission
- `GET /v1/status/<id>`
  - `<id>` 可以是 submission id，也可以是单个 job id

## Public Submit Schema

公开提交配置按 `input_source` 使用不同的严格白名单。

`input_source: structure` 接受下面这些 key：

```yaml
mode: predict_or_train
structures: /abs/path/to/POSCAR_or_structure_dir
model: /abs/path/to/model.hamnet.pt
nao_max: 14
out: /abs/path/to/results_dir
input_source: structure_or_openmx_dft
supercell: [1, 1, 1]
openmx_scf_max_iter: 100
openmx_ncpus: 4
prepare_ntasks: 4
molecular_dynamics: false
```

`input_source: openmx_dft` 只接受最小配置：

```yaml
mode: predict_or_train
structures: /abs/path/to/openmx_dft_dataset
model: /abs/path/to/model.hamnet.pt
nao_max: 14
out: /abs/path/to/results_dir
input_source: openmx_dft
```

其中：

- 必填：
  - `mode`
  - `structures`
  - `out`
- 互斥条件：
  - `predict` 模式必须给 `model`
  - `predict` 模式不能给 `nao_max`
  - `train` 模式必须在 `model` 和 `nao_max` 中二选一
- 选填：
  - `input_source`
  - `supercell`
  - `openmx_scf_max_iter`
  - `openmx_ncpus`
  - `prepare_ntasks`
  - `molecular_dynamics`

额外约束：

- `mode` 只能是 `predict` 或 `train`
- `structures` 指向单个结构文件，或包含多个结构 case 的目录
- `input_source`
  - 默认是 `structure`
  - `openmx_dft` 表示 `structures` 指向共享文件系统上的现成 OpenMX DFT 数据目录，不再打包上传
- `model` 必须是 `.hamnet.pt`
- `supercell`
  - 只能是 YAML list，且必须恰好 3 个正整数，例如 `supercell: [2, 2, 2]`
  - 默认值是 `[1, 1, 1]`
  - 不接受字符串 `"2 2 2"`，也不接受 3x3 整数矩阵
- `input_source: openmx_dft` 时：
  - 不接受 `supercell`
  - 不接受 `openmx_scf_max_iter`
  - 不接受 `openmx_ncpus`
  - 不接受 `prepare_ntasks`
  - 不接受 `molecular_dynamics`
  - 上述 key 即使写成默认值也会被拒绝
  - `structures` 必须是目录树，不支持单个文件
  - 当前按目录识别 case，不依赖 `task.json`
- `train` 模式下：
  - `nao_max` 只支持 `14`、`19`、`26`
  - `input_source: structure` 时，`openmx_scf_max_iter` 必须大于 `0`
  - `input_source: openmx_dft` 时，不需要也不接受 `openmx_scf_max_iter`
- 所有公开提交都从结构开始，不接受用户直接提交 `graph_data.npz`

## Config Examples

### Predict

```yaml
mode: predict
structures: ./examples/Si/POSCAR
model: ./path/to/model.hamnet.pt
out: ./results/Si_predict

supercell: [1, 1, 1]
openmx_scf_max_iter: 100
openmx_ncpus: 4
molecular_dynamics: false
```

### Predict From Existing OpenMX DFT Outputs

当数据集已经完成 OpenMX DFT，并且每个 snapshot 目录中已经放好了 `POSCAR`、`openmx.dat`、`overlap.scfout` 与 `SystemName.scfout` 这类文件时，可以直接提交共享路径：

```yaml
mode: predict
structures: /shared/path/to/testset
model: /shared/path/to/model.hamnet.pt
out: ./results/testset_predict

input_source: openmx_dft
```

说明：

- `structures` 必须是共享文件系统绝对路径，backend 直接读取，不会再打 tar 上传
- `prepare` 仍然会执行，但只负责从现成 OpenMX 输出生成标准 `graph_data.npz`
- `supercell`、`openmx_scf_max_iter`、`openmx_ncpus`、`prepare_ntasks`、`molecular_dynamics` 都不能出现在该模式配置中
- case 识别基于目录内容，不依赖 `task.json`

### Fresh Train

fresh train 不给模型，而是显式给 `nao_max`：

```yaml
mode: train
structures: ./examples/Si_perturbed_10
nao_max: 14
out: ./results/Si_fresh_train_10

supercell: [1, 1, 1]
openmx_scf_max_iter: 100
openmx_ncpus: 4
molecular_dynamics: false
```

### Fine-Tune

fine-tune 给已有 `.hamnet.pt` 模型，不再给 `nao_max`：

```yaml
mode: train
structures: ./examples/Si_perturbed_10_finetune
model: ./results/Si_fresh_train_10/training/artifacts/best.hamnet.pt
out: ./results/Si_finetune_10

supercell: [1, 1, 1]
openmx_scf_max_iter: 100
openmx_ncpus: 4
molecular_dynamics: false
```

## Workflow Behavior

### Predict

`predict` 模式的统一路径是：

```text
structure
  -> (optional) supercell expansion
  -> (optional) md
  -> prepare(OpenMX)
  -> infer(hamnet hot-infer or stage infer)
  -> postprocess(hamkit)
```

说明：

- `input_source: structure` 时，HamBench 从结构出发，`prepare` 会负责 OpenMX 计算与图生成
- `input_source: openmx_dft` 时，`prepare` 会跳过 OpenMX 求解，只把已有 DFT 输出转成标准 `graph_data.npz`
- 如果设置了 `supercell`，会先把输入结构物化成扩胞后的有效结构
- `prepare` 必须生成 `graph_data.npz`
- `infer` 的模型输入来自 `prepare` 产物
- `postprocess` 使用统一编排产物，不再保留旧的公开旁路
- band / berry / hamkit 后处理看到的也是扩胞后的胞；对超胞而言，能带会对应超胞布里渊区

### Train

`train` 模式的统一路径是：

```text
structure(s)
  -> (optional) supercell expansion for each discovered structure
  -> fan-out prepare(OpenMX) for each case
  -> fan-in aggregate graph_data to one LMDB
  -> submission-level hamnet training
```

说明：

- 每个 case workflow 只跑到 `prepare`
- 所有 case 的 `graph_data.npz` 会聚合成一个 LMDB
- 然后启动一次 submission 级训练作业
- 如果设置了 `supercell`，prepare 和训练数据聚合都基于扩胞后的结构
- 如果 `input_source: openmx_dft`，fan-out prepare 会直接复用每个 case 目录中的 OpenMX 输出
- `fresh train`
  - 使用 `nao_max` 创建新模型
- `fine-tune`
  - 从给定 `.hamnet.pt` artifact 继续训练
- 当前只支持：
  - 非 SOC
  - 单节点单 GPU 训练
- 只要任一 case 的 `prepare` 失败，整个 train submission 立即失败，不会继续训练

## Single Structure vs Structure Directory

如果 `input_source: structure` 且 `structures` 指向单个结构文件：

- `molecular_dynamics: false`
  - 先按 `supercell` 物化有效结构，然后进入统一主流程
- `molecular_dynamics: true`
  - 先按 `supercell` 物化有效结构，再做 MD 扩展
  - 每个 `温度 x snapshot` 组合都会成为一个独立 case workflow

如果 `input_source: structure` 且 `structures` 是目录：

- 目录内每个子目录 case，或直接放在目录下的结构文件，都会展开成独立 case workflow
- 如果设置了 `supercell`，会对每个发现到的结构分别扩胞
- 即使 `molecular_dynamics: true`，也不会再做 MD 扩展

如果 `input_source: openmx_dft`：

- `structures` 必须是目录
- Hambench 会递归查找叶子 case 目录
- 一个有效 case 目录必须同时包含：
  - `POSCAR`
  - `openmx.dat`
  - `overlap.scfout`
  - 恰好一个额外的 `*.scfout`
- 每个有效 case 目录会直接展开成一个 workflow

## Supercell Semantics

`supercell` 是 submission 级统一参数，不是某个单独 stage 的局部参数。

- 扩胞发生在 workflow 展开之前
- 扩胞后的结构会写到：
  - `out/inputs/<case_id>/POSCAR`
- 后续 MD / prepare / infer / train / postprocess 全部只使用这个扩胞后的有效结构
- `supercell: [1, 1, 1]` 时不会额外改变晶胞内容，但内部仍按同一条统一逻辑处理

## Molecular Dynamics Defaults

当前 MD 内置默认值来自代码：

- 温度点：`250K ~ 340K`，步长 `10K`
- 快照数：每个温度 `10` 个，总计 `100` 个结构
- 步长：`2.0 fs`
- 预热步数：`100`
- 采样间隔：`20`
- seed base：`12345`

MD 只在“恰好提交 1 个结构”时生效；否则自动跳过。

## Scheduling Model

当前调度模型：

- backend 固定运行在 Slurm CPU 节点
- MD / prepare / postprocess 走 CPU 分区
- predict 的 infer 优先走 GPU hot-infer
- train 的 submission-level 训练走 GPU stage job
- 分区选择由服务端自动探测，不对外暴露配置入口

当前默认资源：

- `md`
  - `1 task x 4 CPU`
- `prepare`
  - `openmx_ncpus task x 1 CPU`
- `infer`
  - `1 task x (1 GPU + 1 CPU)`
- `train`
  - `1 task x (1 GPU + 4 CPU)`
- `postprocess`
  - `1 task x 1 CPU`

## Runtime Layout

默认运行时目录：

```text
HamNext/.hambench_runtime/
```

常见内容：

- `config.yaml`
  - 自动生成的 backend 内部配置
- `backend/server_info.json`
  - 当前 backend 地址
- `backend/backend_state.json`
  - backend bundle 状态
- `state/submissions/`
  - submission 快照
- `state/workflow_state/`
  - workflow 快照
- `state/stage_state/jobs/`
  - stage job 快照
- `state/hot_infer/`
  - hot-infer 服务状态
- `log/`
  - backend / bundle 日志
- `redis/`
  - Redis 数据目录

`start` 开启新服务时会清空旧的 `.hambench_runtime/`，但不会删掉 `results/`。

## Execution Assumptions

当前代码的实际执行假设：

- `python -m hambench ...` 使用的当前 Python 解释器，会被 backend、stage jobs、hot-infer 继续复用
- MD 阶段默认调用：
  - 外部 LAMMPS 二进制：`/data/home/hzshi/build-lammps-mace-kk/lmp`
  - 并先执行：`source /ssd/app/anaconda3/bin/activate deepmd`
- 后处理通过 backend 当前 Python 解释器直接导入 `hamkit` 执行

因此，启动 HamBench 时应确保当前 Python 环境已经具备：

- `hambench`
- `hamnet`
- `hamkit`
- OpenMX 前处理所需依赖

## Status Semantics

### `status`

```bash
python -m hambench status
```

返回当前仍在运行中的 submission 列表。

### `status --sub_id`

```bash
python -m hambench status --sub_id <submission_id>
```

返回 submission 聚合视图，典型字段包括：

- `Mode`
- `State`
- `Progress`
- `Out`
- `Train Init`
- `Best Model`
- `Last Model`
- 每个 case 的 `CASE_ID / JOB_ID / STATE / STAGE / NOTE`

### `status --job_id`

```bash
python -m hambench status --job_id <job_id>
```

返回单个 case workflow 视图，典型字段包括：

- `Job`
- `State`
- `Stage`
- `Message`
- `Structure`
- `Workdir`
- `Artifacts`

常见 workflow 状态：

- `submitted_to_md`
- `submitted_to_prepare`
- `submitted_to_infer`
- `submitted_to_postprocess`
- `completed`
- `failed`
- `interrupted`

对于 `train` submission：

- case workflow 成功后，通常会显示：
  - `prepare completed; waiting for submission-level train`
- 训练阶段状态在 submission 级显示：
  - `waiting_for_prepare`
  - `submitted_to_train`
  - `training`
  - `completed`
  - `failed`
  - `interrupted`

## Results Layout

### Predict Output

典型输出目录：

```text
out/
  report.md
  report.json
  inputs/
    case_xx/
      POSCAR
  cases/
    case_xx/
      prepare/
        graph/graph_data.npz
        openmx/
      infer/
        graph/graph_data.npz
        prediction/
          prediction_hamiltonian.npy
          hamiltonian_output.npz
      postprocess/
        nn/
          report.json
        dft/
          report.json
        comparison/
          hamiltonian/
          band/
          berry/
      status/SUCCESS.json
```

说明：

- submission 根目录固定会生成：
  - `report.md`
  - `report.json`
- 如果设置了 `supercell`，submission 根目录还会生成：
  - `inputs/<case_id>/POSCAR`
  - 这里保存的是统一编排真正使用的扩胞后结构
- 每个 case 在 `prepare/graph/` 下会保留前处理生成的 `graph_data.npz`
- 每个 case 在 `infer/prediction/` 下会保留：
  - `prediction_hamiltonian.npy`
  - `hamiltonian_output.npz`
- 每个 case 在 `postprocess/nn/` 下会保留 HamKit 神经网络结果的 `report.json`
- 如果做了 DFT 参考后处理，会在 `postprocess/dft/` 下生成 DFT 侧的 `report.json`

### Predict Comparison Files

当满足以下条件时，会额外生成 DFT 对比文件：

- `openmx_scf_max_iter > 0`
- `prepare` 产物里包含 DFT 参考哈密顿量

当前实现会生成下列对比文件。

#### Hamiltonian Comparison

目录：

```text
cases/case_xx/postprocess/comparison/hamiltonian/
```

文件：

- `dft_hamiltonian_reference.npy`
- `dft_hamiltonian_comparison.json`
- `dft_hamiltonian_comparison.npz`
- `hamiltonian_heatmaps.png`
- `hamiltonian_scatter.png`

其中：

- `hamiltonian_heatmaps.png`
  - 是一个双 panel 热图
  - 左图是 `DFT Hamiltonian`
  - 右图是 `HamNext Hamiltonian`
- `hamiltonian_scatter.png`
  - 横轴是 `DFT Hamiltonian` 的矩阵元
  - 纵轴是 `HamNext Hamiltonian` 的对应矩阵元
  - 带一条 `y = x` 的虚线，用于直接看两者是否对齐

#### Band Comparison

当请求了 `band` 任务时，会生成：

```text
cases/case_xx/postprocess/comparison/band/band_comparison.png
cases/case_xx/postprocess/comparison/band/band_overlay.png
```

其中：

- `band_comparison.png`
  - 是一个双 panel 能带对比图
  - 左图是 `HamNext`
  - 右图是 `DFT`
- `band_overlay.png`
  - 是一张单 panel 叠加图
  - `HamNext` 和 `DFT` 的能带画在同一张图里
  - 用不同颜色区分，便于直接看两套能带是否重合

#### Berry Curvature Comparison

当请求了 `berry` 任务时，会生成：

```text
cases/case_xx/postprocess/comparison/berry/
  berry_curvature_comparison.json
  berry_curvature_comparison.npz
  berry_curvature_heatmaps.png
```

其中：

- `berry_curvature_heatmaps.png`
  - 是一个双 panel 热图
  - 左图是 `DFT Berry Curvature`
  - 右图是 `HamNext Berry Curvature`
- 当前只支持 `mp` 模式比较
- 对 3D 体系，比较的是 `kz = 0` 切片
- 对比指标会写入 `berry_curvature_comparison.json`

### Train Output

典型输出目录：

```text
out/
  report.md
  report.json
  inputs/
    case_xx/
      POSCAR
  cases/
    case_xx/
      prepare/
        graph/graph_data.npz
        openmx/
      status/SUCCESS.json
  training/
    dataset/
      graph_data.lmdb/
      split.npz
    checkpoints/
      epochXXX-val....ckpt
      last.ckpt
    artifacts/
      best.hamnet.pt
      last.hamnet.pt
```

说明：

- submission 根目录固定会生成：
  - `report.md`
  - `report.json`
- 如果设置了 `supercell`，submission 根目录还会生成：
  - `inputs/<case_id>/POSCAR`
- `training/dataset/`
  - 保存聚合后的训练数据
  - `graph_data.lmdb/` 是所有 case 的图数据 LMDB
  - `split.npz` 是随机生成的 train/val 划分
- `training/checkpoints/`
  - 保存 Lightning checkpoint
  - 通常包括：
    - `epochXXX-val....ckpt`
    - `last.ckpt`
    - `model.hamnet.pt`
- `training/artifacts/`
  - 保存最终导出的 HamNet artifact
  - `best.hamnet.pt`
  - `last.hamnet.pt`
- `fresh train` 与 `fine-tune` 都写到同一套训练输出结构里
- `train` 模式不生成 `infer/postprocess/comparison` 这些预测阶段结果或对比图

如果同名输出目录已存在，`submit` 会在 workflow 展开前先清空整个 submission 输出根目录，再写入新结果；这样不会复用旧的 MD / case / comparison 残留内容。
