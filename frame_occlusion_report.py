"""Build NTU60 X-Sub frame-occlusion comparison tables from recorded results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


FRAME_COUNTS = (0, 10, 20, 30, 40, 50)
PAPER = 'https://eprints.lancs.ac.uk/id/eprint/230263/1/SKELETON_PROMPT.pdf#page=26'
ACLNET = 'https://github.com/firework8/ACLNet/blob/main/data/README.md#experimental-results'
PUBLISHED = (
    ('ST-GCN', '单流骨架', (80.7, 69.3, 57.0, 44.5, 34.5, 24.0)),
    ('2s-AGCN', '关节 + 骨', (88.5, 74.8, 60.8, 49.7, 38.2, 28.0)),
    ('MS-G3D', '表 16 未注明具体流', (87.3, 77.6, 65.7, 54.3, 41.9, 30.1)),
    ('3s RA-GCN', '3 个激活流，共用坐标、差分和相对坐标', (87.3, 83.9, 76.4, 66.3, 53.2, 38.5)),
    ('3s PDGCN', '表 16 标注 3s，未注明各流输入', (87.5, 83.9, 76.6, 66.7, 53.9, 40.0)),
    ('SkeleFormer (Input Fusion)', '关节 + 骨 + 速度，输入端融合', (91.8, 82.8, 74.5, 63.5, 50.2, 36.6)),
    ('SkeleFormer (JMSF)', '关节 + 骨 + 速度，JMSF 多流融合', (93.1, 85.0, 77.9, 67.9, 55.5, 41.7)),
)
EXPERIMENTS = (
    ('GCN-Mamba', '坐标 + 模型内部速度，5 × 20', '本项目原版权重'),
    ('GCN-Mamba + 状态更新', '坐标 + 模型内部速度，5 × 20', '本项目改进版'),
    ('ACLNet Joint', 'Joint，原生 10 × 100', ACLNET),
)


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_comparison(output, summaries=()):
    measured = {result['model']: result for result in summaries if result.get('full_xsub')}
    if len({result['mask_manifest_sha256'] for result in measured.values()}) > 1:
        raise ValueError('Measured rows must reuse the same raw-window manifest')
    rows = []
    for model, inputs, values in PUBLISHED:
        rows.append((model, '论文报告值', inputs, *[f'{v:.1f}' for v in values],
                     f'{mean(values[1:]):.2f}', PAPER))
    for model, inputs, source in EXPERIMENTS:
        summary = measured.get(model)
        if summary is None:
            rows.append((model, '待测', inputs, *(['待测'] * 7), source))
            continue
        values = [summary['top1_by_frames'][str(frames)] for frames in FRAME_COUNTS]
        rows.append((model, '同清单实测', inputs, *[f'{v:.3f}' for v in values],
                     f'{mean(values[1:]):.3f}', f"{source}，mask seeds {summary['mask_seeds']}"))

    fields = ('方法', '来源类别', '输入与推理', *(f'{n} 帧' for n in FRAME_COUNTS), '遮挡均值', '来源')
    write_csv(output / 'comparison.csv', fields, (dict(zip(fields, row)) for row in rows))
    md = ['# NTU60 X-Sub 连续整帧遮挡', '',
          '指标为 Top-1 (%)。遮挡均值只含 10–50 帧五档。论文报告值沿用原预处理、输入与掩码。', '',
          '| ' + ' | '.join(fields) + ' |', '| ' + ' | '.join(['---'] * len(fields)) + ' |']
    for row in rows:
        source = '[Skeleton-Prompt 表 16]' if row[-1] == PAPER else None
        if source:
            row = (*row[:-1], f'{source}({PAPER})')
        md.append('| ' + ' | '.join(row) + ' |')
    references = [(model, values) for model, _, values in PUBLISHED if model.startswith('SkeleFormer')]
    for model, summary in measured.items():
        if not model.startswith('GCN-Mamba'):
            continue
        md.extend(('', f'### {model} 与 SkeleFormer 在较长遮挡下的差距', '',
                   '差距以本项目实测减去论文报告值计算，单位为百分点。', '',
                   '| 参照 | 30 帧 | 40 帧 | 50 帧 |', '| --- | --- | --- | --- |'))
        for reference, values in references:
            differences = [summary['top1_by_frames'][str(n)] - values[FRAME_COUNTS.index(n)]
                           for n in (30, 40, 50)]
            md.append('| ' + ' | '.join((reference, *[f'{d:+.3f}' for d in differences])) + ' |')
    (output / 'comparison.md').write_text('\n'.join(md) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--summary', type=Path, action='append', default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_comparison(args.output, [json.loads(path.read_text(encoding='utf-8')) for path in args.summary])


if __name__ == '__main__':
    main()
