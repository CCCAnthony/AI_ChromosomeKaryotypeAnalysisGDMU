dataset_type = 'WPDataset'
# data_root = 'data/dior/'
data_root = '../5_WP/'
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadOBBAnnotations', with_bbox=True,
         with_label=True, with_poly_as_mask=True),
    dict(type='Resize', img_scale=[(1024,1024)], keep_ratio=True),
    dict(type='OBBRandomFlip', h_flip_ratio=0.5, v_flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='RandomOBBRotate', rotate_after_flip=True,
         angles=(-20, 20), vert_rate=1.),
    dict(type='Pad', size_divisor=32),
    dict(type='Mask2OBB', obb_type='obb'),
    dict(type='OBBDefaultFormatBundle'),
    dict(type='OBBCollect', keys=['img', 'gt_bboxes', 'gt_obboxes', 'gt_labels'])
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipRotateAug',
        img_scale=[(1024,1024)],
        h_flip=True,
        v_flip=True,
#         h_flip=False,
#         v_flip=False,
        rotate=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='OBBRandomFlip'),
            dict(type='Normalize', **img_norm_cfg),
            dict(type='RandomOBBRotate', rotate_after_flip=True),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='OBBCollect', keys=['img']),
        ])
]
# #def forward(self,reduction='mean',loss_weight=1.0):
#    super()
# does evaluation while training
# uncomments it  when you need evaluate every epoch
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=1,
    train=dict(
        type=dataset_type,
        xmltype='obb',
        imgset=data_root + 'ImageSets/Main/trainval_0.9.txt',
        ann_file=data_root + 'Annotations/',
        img_prefix=data_root + 'JPEGImages/',
        pipeline=train_pipeline),
    val=dict(
        type=dataset_type,
        xmltype='obb',
        imgset=data_root + 'ImageSets/Main/test_0.9.txt',
        ann_file=data_root + 'Annotations/',
        img_prefix=data_root + 'JPEGImages/',
        pipeline=test_pipeline),
    test=dict(
        type=dataset_type,
        xmltype='obb',
        imgset=data_root + 'test-ImageSets/test_0.9.txt',
        ann_file=data_root + 'test-Annotations/',
        img_prefix=data_root + 'test-JPEGImages/',
        pipeline=test_pipeline))
evaluation = dict(metric='mAP')

# optimizer
optimizer = dict(type='SGD', lr=0.005, momentum=0.9, weight_decay=0.001)
#optimizer = dict(type='Adam', lr=0.005, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.001)
optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))
# learning policy
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.01,
    step=[48, 66])
total_epochs = 72
# disable evluation, only need train and test
# uncomments it when use trainval as train
# data = dict(
#     samples_per_gpu=4,
#     workers_per_gpu=2,
#     train=dict(
#         type=dataset_type,
#         xmltype='obb',
#         imgset=data_root + 'ImageSets/Main/trainval.txt',
#         ann_file=data_root + 'Annotations/obb',
#         img_prefix=data_root + 'JPEGImages/',
#         pipeline=train_pipeline),
#     test=dict(
#         type=dataset_type,
#         xmltype='obb',
#         imgset=data_root + 'ImageSets/Main/test.txt',
#         ann_file=data_root + 'Annotations/obb',
#         img_prefix=data_root + 'JPEGImages/',
#         pipeline=test_pipeline))
# evaluation = None
