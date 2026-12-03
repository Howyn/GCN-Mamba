# NTU60 X-Sub 原始帧连续遮挡评测

本轮用 160 轮干净训练留下的第 153 轮最佳权重。历史五采样干净 Top-1 为 88.967%。新评测固定采样随机状态，先逐条复核原生 collate 的输入，再对两种入口首批的平均 logits 做数值比对。历史运行的 DataLoader 随机状态没有写入 checkpoint，固定采样后的干净准确率应作为新一轮的配对起点。

## 窗口、时间轴和采样

- 读取已审计的 CTR-GCN X-Sub 测试分区。优先使用 NPZ 的 `names_test`。旧 NPZ 使用元数据给出行序候选，再逐条从原始 `.skeleton` 重建 SGN 坐标，验证样本 ID、坐标和时间顺序。
- 原版 `Tolist_fix` 会删掉全零帧和缺失人员。新入口只在干净输入上确定原版的人员 token 和采样位置，并保存每个 token 对应的原始采集帧。SGN 可能按人员压紧轨迹，即使两个 token 来自同一存档行，也分别追踪其采集帧。
- 对每个样本在原序列前 `min(100, 最后一个有效原始帧 + 1)` 帧内均匀选择连续窗口。坐标为 0 起始，右端开区间。窗口长度最多取有效范围，短样本留在测试分母中。没有观测的自然缺帧仍占据原始时间轴。
- 以遮挡 seed、档位和样本 ID 决定窗口。0 帧与全部遮挡档共用相同的五组 20 步采样索引。窗口内每个被采样人员 token 的 75 个坐标统一清零。原版从遮挡后的相邻人员 token 计算差分，首步补零。五组 logits 取平均后计算 Top-1。
- RA-GCN 论文 IV-F 写的是前 100 帧内随机窗口。用户给出的公开 `Occlusion_time` 实现把窗口固定在索引 50 左右。这里采用论文所述随机窗口，并独立保存窗口清单。 [RA-GCN 论文](https://arxiv.org/html/2008.03791#S4.SS6) · [公开代码](https://github.com/wqk666999/RA-GCNv2/blob/master/src/dataprocessor.py)

## GCN-Mamba 第一次实测

```bash
set -o pipefail
BASE=/root/autodl-tmp
cd "$BASE/GCN-Mamba"
git pull --ff-only origin main
PY="$BASE/venv-ctr-infer/bin/python"
DATA="$BASE/ctr-gcn/data/ntu/NTU60_CS.npz"
RAW="$BASE/ntu60/nturgbd_raw/nturgb+d_skeletons"
WEIGHT="$BASE/gcn-mamba-t20-b64.TdSJbU/best.pth"
RUN=$(mktemp -d "$BASE/gcn-mamba-frame-occlusion.XXXXXX")
printf 'Run directory %s\n' "$RUN"
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0

"$PY" -u evaluate_frame_occlusion.py --data-path "$DATA" --raw-dir "$RAW" \
  --checkpoint "$WEIGHT" --output "$RUN/smoke" --mask-seeds 2026 --limit 16 \
  |& tee "$RUN/smoke.log" &&
"$PY" -u evaluate_frame_occlusion.py --data-path "$DATA" --raw-dir "$RAW" \
  --checkpoint "$WEIGHT" --output "$RUN/seed2026" --mask-seeds 2026 \
  |& tee "$RUN/seed2026.log"
```

全量运行输出 `NATIVE_PARITY_OK samples=16487`、六条 `OCCLUSION` 和 `OCCLUSION_OK`。`smoke` 的子集结果用于管线检查。首次全量运行逐条验证原始骨架及帧对应，每处理 1,000 条输出一次进度。若某行无法与原始 `.skeleton` 对齐，记录报错中的样本 ID 和行号。

第一次实测成功后，在相同命令行环境复测三个遮挡种子。复用干净采样文件和权重，种子 2026 仍对应原窗口。

```bash
"$PY" -u evaluate_frame_occlusion.py --data-path "$DATA" \
  --sampling "$RUN/seed2026/sampling.npz" --checkpoint "$WEIGHT" \
  --output "$RUN/three-seeds" --mask-seeds 2026 2027 2028 \
  |& tee "$RUN/three-seeds.log"
```

每次运行写入 `sampling.npz`、`mask_manifest.csv`、`predictions.csv`、`metrics.csv`、`summary.json`、`comparison.csv` 和 `comparison.md`。`nominal_frames` 为请求档位，`actual_frames` 为裁短后的窗口长度，`clean_frames_covered` 为窗口内原本有观察的帧数，`sampled_unique_raw_frames` 为五个视角中命中的不同采集帧数，`sampled_tokens_per_view` 为每视角命中的人员 token 数。`seed=0` 仅标记三份遮挡种子共用的 0 帧评估。三种子反映同一训练权重对窗口位置的变化，训练间稳定性需要独立训练种子。

## ACLNet Joint 复测

官方 NTU60 X-Sub Joint 权重报告 91.44%。配套仓库配置使用原生 `ntu60_3danno.pkl`、首帧中心化和人物裁帧、Joint 输入、10 个 100 步视角及概率平均。原论文的遮挡表为部件遮挡。这里用作者注释和原生视角跑干净推理，再读取 GCN-Mamba 的窗口 CSV。ACLNet 注释有独立去噪和 FP16 存储。评估逐人将干净注释中的姿态与原始文件帧做精确、单调的对齐，核对原生清洁输入一致，再对采样后的坐标应用窗口。对齐失败或存在多义时，输出具体样本 ID 并停止该比较。 [ACLNet 配置](https://github.com/firework8/ACLNet/blob/main/configs/ntu60_xsub/j.py) · [作者权重与报告](https://github.com/firework8/ACLNet/blob/main/data/README.md#experimental-results) · [发布的权重文件](https://huggingface.co/firework8/ACLNet/blob/main/ntu60_xsub/j_1/best_top1_acc_epoch_148.pth) · [PYSKL 注释生成](https://github.com/kennymckormick/pyskl/blob/main/tools/data/ntu_preproc.py)

在 AutoDL 上按 [ACLNet 安装说明](https://github.com/firework8/ACLNet#installation)建独立环境后，设置其 Python 和仓库路径。下列命令使用可信的官方标注和权重，先做完整干净推理，再做全量共享掩码推理。

```bash
ACL="$BASE/ACLNet"                    # 官方 ACLNet 克隆
ACL_PY=/path/to/conda/envs/aclnet/bin/python
mkdir -p "$BASE/acl-assets"
ACL_WEIGHT="$BASE/acl-assets/best_top1_acc_epoch_148.pth"
ACL_ANNO="$BASE/acl-assets/ntu60_3danno.pkl"

curl -fL --retry 3 -o "$ACL_WEIGHT" \
  'https://huggingface.co/firework8/ACLNet/resolve/main/ntu60_xsub/j_1/best_top1_acc_epoch_148.pth'
printf '%s  %s\n' 8106680babcd4a9831fe58babc9c24db7fa454e548ddabdbd9ef953539ffe16e "$ACL_WEIGHT" | sha256sum -c -
curl -fL --retry 3 -o "$ACL_ANNO" \
  'https://download.openmmlab.com/mmaction/pyskl/data/nturgbd/ntu60_3danno.pkl'

export PYTHONPATH="$ACL${PYTHONPATH:+:$PYTHONPATH}"
CFG="$ACL/configs/ntu60_xsub/j.py"
MASK="$RUN/three-seeds/mask_manifest.csv"  # 或先用 seed2026/mask_manifest.csv
"$ACL_PY" -u evaluate_aclnet_occlusion.py --config "$CFG" --checkpoint "$ACL_WEIGHT" \
  --annotation "$ACL_ANNO" --manifest "$MASK" --output "$RUN/acl-clean" --clean-only

"$ACL_PY" -u evaluate_aclnet_occlusion.py --config "$CFG" --checkpoint "$ACL_WEIGHT" \
  --annotation "$ACL_ANNO" --manifest "$MASK" --raw-dir "$RAW" --output "$RUN/acl-shared-masks"

"$PY" frame_occlusion_report.py --output "$RUN/comparison" \
  --summary "$(dirname "$MASK")/summary.json" --summary "$RUN/acl-shared-masks/summary.json"
```

查看 `clean.json` 中的 `native_clean_top1` 与官方值。组合对比表要求实测行的窗口清单 SHA256 相同。论文表里的 SkeleFormer Input Fusion 和 JMSF 等均采用各自论文预处理。主要机制结论来自同一个窗口清单上的 GCN-Mamba 配对实验。要训练或挑选改进规则，使用官方训练集内的验证分区。

## 本地检查

```bash
python -m unittest -v test_frame_occlusion
```

CPU 测试覆盖原生五视角输入对齐、双人采集帧及自然缺帧追踪、连续窗口截短与种子复现、ACLNet 时间轴匹配和六档导出。真实数据、CUDA 权重和 Top-1 通过 AutoDL 运行填写。

## 五组状态与速度消融

以下五组共用已经完成的 seed 2026 基线目录 `/root/autodl-tmp/gcn-mamba-frame-occlusion.9PnZS5/seed2026`、第 153 轮最佳权重、五视角采样索引和原始帧窗口。评测只做推理，原版和所有改动复用同一组权重。

| 输出名 | 推理变化 |
| --- | --- |
| `A` | 原版 Mamba 与速度差分 |
| `A_freeze` | 缺失 token 的输入写入和状态衰减都暂停 |
| `A_state` | 缺失 token 停止写入，按原始帧间隔衰减状态 |
| `A_velocity` | 修正受缺口影响的速度差分 |
| `A_state_velocity` | 状态与速度两处修改同时启用 |

状态规则仅改变 SSM 的缺失位置。`A_state` 用通道基准步长 `softplus(dt_proj.bias)` 乘以间隔原始帧数和系数 `0.05`。每个视角内，同一个缺失采集帧出现于两个采样人员位置时只计一次该帧的经过时间。然后按原版关节优先布局映射到各关节序列。`A_velocity` 在缺失位置清除差分，恢复后用同一 Kinect 轨迹的最近有效观测估计跨缺口速度。评测从原始骨架重建轨迹 ID 并重新核对已保存的采样帧，避免把 SGN 合并同一人员槽位的不同轨迹当成同一个人。正常可见区间使用原差分。实验使用合成遮挡的已知可观测标记，`0.05` 是本轮预先指定的探索系数，正式参数选择应使用训练集内独立验证。

在 AutoDL 执行：

```bash
(
  set -e
  BASE=/root/autodl-tmp
  cd "$BASE/GCN-Mamba"
  git pull --ff-only https://github.com/Howyn/GCN-Mamba.git main
  RUN=$(mktemp -d "$BASE/gcn-mamba-state-ablation.XXXXXX")
  printf '%s\n' "$RUN" > "$BASE/gcn-mamba-ablation-last-run.txt"
  nohup bash run_state_ablation_autodl.sh "$RUN" > "$RUN/launcher.log" 2>&1 < /dev/null &
  echo "后台 PID $!，结果目录 $RUN"
)
```

脚本先用 32 条样本走完五组，再跑 16,487 条的六档全量评测。它核对第一个干净 batch 的 logits 和全部 `A` 组的逐样本预测。完整结果和 `ABLATION_OK` 齐备后，落盘并调用 AutoDL 关机。查看结果：

```bash
RUN=$(cat /root/autodl-tmp/gcn-mamba-ablation-last-run.txt)
tail -F "$RUN/run.log"
```

关机后重连，读取 `$RUN/results/comparison.md`、`metrics.csv` 和 `summary.json`。逐样本结果保存在同目录的 `predictions.csv`。另有 `sampled_tracks.npz` 用于复查轨迹对应关系。

## 冻结与速度修正的四组配对实验

`freeze-motion` 配置对比原版 `A`、仅冻结 `A_freeze`、仅速度修正 `A_velocity` 和冻结加速度修正 `A_freeze_velocity`。组合将修正速度送入原版编码器，并在缺失 token 上冻结 Mamba 状态。四组共用原权重与五视角采样索引。速度修正与冻结各自沿用上一轮规则。

在 AutoDL 执行下列命令。先用 `MODE=explore` 跑 seed 2026。检查结果后，将首行改为 `MODE=confirm`，用相同命令跑 2027、2028。复测模式用原版评测入口和保存的采样索引生成两个种子的遮挡清单与原版预测，存放在本次目录的 `reference/`。四组推理对每个种子共享清单，复测表分别列出两个种子。两种模式都只在结果通过核对并完整落盘后请求关机。

```bash
MODE=explore
(
  set -e
  BASE=/root/autodl-tmp
  REF="$BASE/gcn-mamba-frame-occlusion.9PnZS5/seed2026"
  cd "$BASE/GCN-Mamba"
  git pull --ff-only https://github.com/Howyn/GCN-Mamba.git main
  RUN=$(mktemp -d "$BASE/gcn-mamba-freeze-motion-${MODE}.XXXXXX")
  printf '%s\n' "$RUN" > "$BASE/gcn-mamba-freeze-motion-${MODE}-last-run.txt"
  nohup bash run_state_ablation_autodl.sh "$RUN" "$REF" "$MODE" > "$RUN/launcher.log" 2>&1 < /dev/null &
  echo "后台 PID $!，结果目录 $RUN"
)
```

结果在 `results/comparison.md`、`comparison.csv`、`metrics.csv` 和 `summary.json`。汇总表包括 10–20 帧、30–50 帧两段均值。`metrics.csv` 记录每档相对原版、仅冻结和仅速度修正的百分点差值。

## 同轨迹插值对照

`interpolation` 模式在 seed 2026 上配对比较原版 `A`、插值后原版推理 `A_interpolation` 和冻结加速度修正 `A_freeze_velocity`。对同一 Kinect 轨迹，按原始采集帧号取遮挡两端最近的可见姿态，采用线性插值。只有一端可见时复制该端，双端均无可见姿态时继续置零。端点可来自五视角没有采到的原始帧。填充值按已保存的索引送入模型，位置、速度分支和 Mamba 都走原版推理。三组共享原权重、SGN 预处理和干净序列重建的采样及轨迹映射。插值适用于离线评测，可利用缺口后的观测。

```bash
(
  set -e
  BASE=/root/autodl-tmp
  cd "$BASE/GCN-Mamba"
  git pull --ff-only https://github.com/Howyn/GCN-Mamba.git main
  RUN=$(mktemp -d "$BASE/gcn-mamba-interpolation.XXXXXX")
  printf '%s\n' "$RUN" > "$BASE/gcn-mamba-interpolation-last-run.txt"
  nohup bash run_state_ablation_autodl.sh "$RUN" \
    "$BASE/gcn-mamba-frame-occlusion.9PnZS5/seed2026" interpolation \
    > "$RUN/launcher.log" 2>&1 < /dev/null &
  echo "后台 PID $!，结果目录 $RUN"
)
```

日志出现 `ABLATION_OK samples=16487 conditions=6 methods=3` 且结果齐全后，脚本请求关机。`results/comparison.md` 给出六档和分段均值，`results/metrics.csv` 中的 `gain_vs_interpolation_pp` 为相对插值的百分点差值。

## 插值信息范围与状态写入消融

将上面命令的最后一个模式参数换成 `interpolation-gate`。该模式对比原版 `A`、只用单个视角的可见采样帧补缺口 `A_interpolation_sampled`、原始时间轴插值 `A_interpolation` 和插值加状态写入门控 `A_interpolation_gated`。后两组共用完全相同的补齐坐标和编码特征。门控仅在成功补齐的 token 上将 Mamba 的输入写入系数 B 乘以 `0.5`。状态转移、读出和速度计算走原规则，缺少两端观测而继续置零的位置也走原规则。每档首个实际推理批次以系数 `1.0` 核对显式扫描与原生 Mamba 的输出。

建议将目录前缀和记录文件分别设为 `gcn-mamba-interpolation-gate.XXXXXX` 和 `gcn-mamba-interpolation-gate-last-run.txt`，方便区分两次运行。全量成功标志是 `ABLATION_OK samples=16487 conditions=6 methods=4`。`gain_vs_interpolation_pp` 用于查看门控和采样帧插值相对原始时间轴插值的逐档差值。

## 可见原点审计与正式复测

`run_formal_ntu60_autodl.sh` 支持四种模式，沿用保存的五视角采样和原始帧遮挡规则。

- `audit` 复用历史权重，分别跑原 SGN 原点和可见原点，只用 seed 2026。`statistics/normalization_audit.csv` 提供各档、各方法及原参考帧可见或被遮子集的修正前后 Top-1。
- `train-audit` 先以训练种子 1337 跑 160 轮，按内部验证选新权重。再固定该权重和 seed 2026 的采样窗口，在官方测试集对比原 SGN 原点和可见原点。训练日志在 `train-1337/train.log`，两份全量结果在 `original-origin/`、`visible-origin/`，对照结果在 `statistics/normalization_audit.csv`。
- `confirm-gate` 复用指定的 `train-audit` 结果目录中的 `train-1337/best.pth`，仅跑 seed 2027、2028 的可见原点评测。写入系数固定为 `0.5`。同时核对 2026 的权重、采样、坐标指纹和干净预测正确性，在 `statistics/gate_confirmation.md` 与 `.csv` 并列汇总三个遮挡种子。调用形式为 `bash run_formal_ntu60_autodl.sh RUN_DIRECTORY confirm-gate TRAIN_AUDIT_DIRECTORY`。
- `formal` 使用被试 9、18、34、38 做内部验证，其余 16 人训练。三个训练种子 1337、1338、1339 均按干净内部验证 Top-1 选权重。训练阶段只读训练分区。方案固定后，才用官方测试分区和窗口种子 2026、2027、2028 跑配对评测。

原参考帧可见时，坐标继续使用原有原点。原参考帧被遮时，从首位人体的首个可见原始帧取第 2 个关节重新平移，首位人体完全不可见时使用其他可见人体。若窗外无人可见，缺失输入保留零值。插值仍只取可见端点。该修正保留干净序列重建的 SGN 人员槽位、轨迹及采样位置，因此实验仍属于已知掩码的离线固定采样设置。

```bash
MODE=train-audit  # audit 使用旧权重，formal 运行完整的多种子复测
(
  set -e
  BASE=/root/autodl-tmp
  cd "$BASE/GCN-Mamba"
  git pull --ff-only https://github.com/Howyn/GCN-Mamba.git main
  mkdir -p "$BASE/GCN-Mamba/results/NTU"
  RUN=$(mktemp -d "$BASE/GCN-Mamba/results/NTU/gcn-mamba-${MODE}.XXXXXX")
  printf '%s\n' "$RUN" > "$BASE/gcn-mamba-${MODE}-last-run.txt"
  nohup bash run_formal_ntu60_autodl.sh "$RUN" "$MODE" > "$RUN/launcher.log" 2>&1 < /dev/null &
  echo "后台 PID $!，结果目录 $RUN"
)
```

全量和统计成功后打印 `FORMAL_NTU60_OK` 并请求关机。需要保持实例运行时，在 `nohup` 前加 `AUTO_SHUTDOWN=0`。正式统计查看 `statistics/paired_summary.json` 和 `statistics/paired_by_condition.csv`。主指标是门控相对同输入插值的 30–50 帧 Top-1 平均差。置信区间以测试被试为重采样单位，条件是本次使用的训练权重及窗口集合。训练种子与遮挡种子的离散程度另行报告。

如果已有 `ntu60/ntu/NTU60_CS_sgn_train_named.npz`，重训入口直接复用。否则从现有 CTR-GCN NPZ 读取训练坐标，逐条用原始骨架确认样本 ID，只保存小型索引 `ntu60/ntu/CTR_NTU60_CS_verified_train_ids.npz`。训练前校验当前训练坐标和标签的 SHA-256。`TRAIN_ID_AUDIT` 表示正在核对样本，`SUBJECT_TRAIN_START` 表示开始重训，进度均在 `run.log`。用 `ps -o pid,ppid,stat,etime,args -p "$(cat "$RUN/pid")" --ppid "$(cat "$RUN/pid")"` 核对启动脚本及子进程。

如果迁移了 AutoDL 文件位置，用绝对路径设置 `NTU60_NPZ`、`NTU60_RAW_DIR`、`GCN_MAMBA_PYTHON` 或 `NTU60_SHARED_PROTOCOL`。默认 NPZ 不存在时，先检查 `ntu60/ntu/NTU60_CS.npz`。只有 SHA-256 匹配历史文件时才用 NPZ。否则入口打印 `RAW_DATA_FALLBACK`，检查所需 `.skeleton` 文件，再直接在内存重建各分区。训练仅重建官方训练分区。评测核对官方测试 ID、标签、原始帧时间轴和已保存的人员采样位置，沿用原窗口清单。结果中会记录坐标来自原始骨架以及重新计算的坐标指纹。该分支无需额外的完整 NPZ，反复评测会重新读取原始骨架。

## 小论文固定实验

`bash run_paper_ntu60_autodl.sh RUN_DIRECTORY TRAIN_AUDIT_DIRECTORY` 复用训练种子 1337、第 92 轮权重。先在留出的 3,939 条训练集内验证样本上，用固定遮挡种子 3107 校准门控。比较五个全局系数和不同的单端、双端系数组合。按验证集 30–50 帧 Top-1 均值选择全局系数和来源系数，并先将选定的方法写入 `locked_config.json`。

随后只用预定的官方测试遮挡种子 2029 跑六档，对比置零、仅采样帧插值、最近姿态填补、原始时间轴线性插值、固定 0.5、验证集最优全局系数和来源门控。最近姿态与线性插值共用原始时间轴上的可见端点。七组共享权重、可见原点、采样和遮挡窗口。汇总见 `results/paper_results.md`、`test_comparison.csv` 和 `test_paired_long_gap.csv`。

完成标志为 `PAPER_NTU60_OK seed=2029 samples=16487`。结果与校验文件写齐后请求关机。将 `AUTO_SHUTDOWN=0` 放在启动命令前可以保留实例运行。
