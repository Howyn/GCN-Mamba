# NTU60 X-Sub 连续整帧遮挡

指标为 Top-1 (%)。遮挡均值只含 10–50 帧五档。论文报告值沿用原预处理、输入与掩码。

| 方法 | 来源类别 | 输入与推理 | 0 帧 | 10 帧 | 20 帧 | 30 帧 | 40 帧 | 50 帧 | 遮挡均值 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ST-GCN | 论文报告值 | 单流骨架 | 80.7 | 69.3 | 57.0 | 44.5 | 34.5 | 24.0 | 45.86 | [Skeleton-Prompt 表 16](https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26) |
| 2s-AGCN | 论文报告值 | 关节 + 骨 | 88.5 | 74.8 | 60.8 | 49.7 | 38.2 | 28.0 | 50.30 | [Skeleton-Prompt 表 16](https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26) |
| MS-G3D | 论文报告值 | 表 16 未注明具体流 | 87.3 | 77.6 | 65.7 | 54.3 | 41.9 | 30.1 | 53.92 | [Skeleton-Prompt 表 16](https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26) |
| 3s RA-GCN | 论文报告值 | 3 个激活流，共用坐标、差分和相对坐标 | 87.3 | 83.9 | 76.4 | 66.3 | 53.2 | 38.5 | 63.66 | [Skeleton-Prompt 表 16](https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26) |
| 3s PDGCN | 论文报告值 | 表 16 标注 3s，未注明各流输入 | 87.5 | 83.9 | 76.6 | 66.7 | 53.9 | 40.0 | 64.22 | [Skeleton-Prompt 表 16](https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26) |
| SkeleFormer (Input Fusion) | 论文报告值 | 关节 + 骨 + 速度，输入端融合 | 91.8 | 82.8 | 74.5 | 63.5 | 50.2 | 36.6 | 61.52 | [Skeleton-Prompt 表 16](https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26) |
| SkeleFormer (JMSF) | 论文报告值 | 关节 + 骨 + 速度，JMSF 多流融合 | 93.1 | 85.0 | 77.9 | 67.9 | 55.5 | 41.7 | 65.60 | [Skeleton-Prompt 表 16](https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26) |
| GCN-Mamba | 待测 | 坐标 + 模型内部速度，5 × 20 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 本项目原版权重 |
| GCN-Mamba + 状态更新 | 待测 | 坐标 + 模型内部速度，5 × 20 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 本项目改进版 |
| ACLNet Joint | 待测 | Joint，原生 10 × 100 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | https://github.com/firework8/ACLNet/blob/main/data/README.md#experimental-results |
