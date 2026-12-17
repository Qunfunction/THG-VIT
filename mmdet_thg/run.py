import argparse
from pathlib import Path

from mmengine.config import Config, DictAction
from mmengine.runner import Runner
from mmdet.apis import DetInferencer
from mmdet.utils import register_all_modules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train', 'test', 'predict'])
    parser.add_argument('--data', type=Path, default=Path('brain'))
    parser.add_argument('--checkpoint')
    parser.add_argument('--work-dir', default='work_dirs/cell_sam_v2')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    args = parser.parse_args()
    if args.mode != 'train' and not args.checkpoint:
        parser.error('Testing and prediction require --checkpoint')

    register_all_modules()
    cfg = Config.fromfile(str(Path(__file__).with_name('cell_sam_v2.py')))
    cfg.work_dir = args.work_dir
    cfg.data_root = str(args.data.resolve())
    for split in ('train', 'val', 'test'):
        cfg[split + '_dataloader'].dataset.data_root = cfg.data_root
        if split != 'train':
            cfg[split + '_evaluator'].ann_file = str(args.data / (split + '.json'))
    if args.checkpoint:
        cfg.load_from = args.checkpoint
        cfg.model.backbone.weights = None
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)

    if args.mode == 'predict':
        pipeline = cfg.test_dataloader.dataset.pipeline
        cfg.test_dataloader.dataset.pipeline = [
            step for step in pipeline if step.type != 'LoadAnnotations']
        infer = DetInferencer(model=cfg, weights=args.checkpoint)
        infer(str(args.data), out_dir=args.work_dir, no_save_pred=False)
    elif args.mode == 'test':
        Runner.from_cfg(cfg).test()
    else:
        Runner.from_cfg(cfg).train()


if __name__ == '__main__':
    main()
