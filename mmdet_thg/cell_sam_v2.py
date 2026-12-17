_base_ = [
    'mmdet::_base_/models/mask-rcnn_r50_fpn.py',
    'mmdet::_base_/default_runtime.py',
]
custom_imports = dict(imports=['mmdet_thg.backbone'], allow_failed_imports=False)

model = dict(
    backbone=dict(_delete_=True, type='THGViT', weights='THG-ViT.pth'),
    neck=None,
    rpn_head=dict(anchor_generator=dict(scales=[2, 4])),
    roi_head=dict(bbox_head=dict(num_classes=3), mask_head=dict(num_classes=3)),
    train_cfg=dict(rpn_proposal=dict(nms_pre=6000, max_per_img=3000)),
    test_cfg=dict(rpn=dict(nms_pre=6000, max_per_img=3000),
                  rcnn=dict(max_per_img=1000)))

data_root = 'brain/'
metainfo = dict(classes=('normal', 'tumor', 'immune'),
                palette=[(255, 255, 255), (30, 144, 255), (255, 0, 0)])
image_size = (512, 512)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True, poly2mask=True),
    dict(type='Resize', scale=image_size, keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=image_size, keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape',
                                         'img_shape', 'scale_factor'))]

train_dataloader = dict(
    batch_size=1, num_workers=0, sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo,
                 ann_file='train.json', data_prefix=dict(img='train/'),
                 pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1, num_workers=0, sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo,
                 ann_file='val.json', data_prefix=dict(img='val/'),
                 test_mode=True, pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=1, num_workers=0, sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='CocoDataset', data_root=data_root, metainfo=metainfo,
                 ann_file='test.json', data_prefix=dict(img='test/'),
                 test_mode=True, pipeline=test_pipeline))
val_evaluator = dict(type='CocoMetric', ann_file=data_root + 'val.json',
                     metric=['bbox', 'segm'], classwise=True)
test_evaluator = dict(type='CocoMetric', ann_file=data_root + 'test.json',
                      metric=['bbox', 'segm'], classwise=True)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=10, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
optim_wrapper = dict(type='OptimWrapper',
                     optimizer=dict(type='AdamW', lr=1e-5, weight_decay=1e-5))
param_scheduler = dict(type='CosineAnnealingLR', by_epoch=True, eta_min=1e-6,
                       T_max=10)
default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=1,
                                     save_best='coco/segm_mAP', rule='greater'))
env_cfg = dict(mp_cfg=dict(mp_start_method='spawn'))
work_dir = 'work_dirs/cell_sam_v2'
