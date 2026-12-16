# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

from mmseg.apis import inference_segmentor, init_segmentor, show_result_pyplot
from mmseg.core.evaluation import get_palette
import os
import cv2
from tqdm import tqdm


def main():
    parser = ArgumentParser()
    # parser.add_argument('--img', default='data/cus/img_dir/train/1..jpg', help='Image file')
    parser.add_argument('--save_mask', type=bool, default=True, # True save mask, False save overlap
                        help='whether to save the mask, if not then save the overlap of original image and mask')
    # parser.add_argument('--config',
    #                     default='/media/hdd/segmentation/4_mmsegmentationbeijing/work_dirs/segformer_mit-b3_8x1_1024x1024_160k_cityscapes/segformer_mit-b3_8x1_1024x1024_160k_cityscapes.py',
    #                     help='Config file')
    parser.add_argument('--config',
                        default='tiweight/segformer_mit-b3_8x1_1024x1024_160k_cityscapes/segformer_mit-b3_8x1_1024x1024_160k_cityscapes.py',
                        help='Config file')
    parser.add_argument('--checkpoint', default='t1weight/iter_157000.pth',
                        help='Checkpoint file')
    parser.add_argument('--out-file', default='t1save', help='Path to output file')
    parser.add_argument(
        '--work-dir',
        help=('if specified, the evaluation metric results will be dumped'
              'into the directory as json'))
    parser.add_argument(
        '--device', default='cuda:1', help='Device used for inference')
    parser.add_argument(
        '--palette',
        default='cityscapes',
        help='Color palette used for segmentation map')
    parser.add_argument(
        '--opacity',
        type=float,
        default=0.5,
        help='Opacity of painted segmentation map. In (0, 1] range.')
    args = parser.parse_args()

    # build the model from a config file and a checkpoint file
    model = init_segmentor(args.config, args.checkpoint, device=args.device)
    # test a single image
    images = os.listdir('image')
    for image in tqdm(images):
        image_path = 'image' + image
        frame = cv2.imread(image_path)
        # result = inference_segmentor(model, image_path)
        result = inference_segmentor(model, frame)
        # show the results
        # show_result_pyplot(
        #     model,
        #     image_path,
        #     result,
        #     get_palette(args.palette),
        #     opacity=args.opacity,
        #     out_file=args.out_file)
        if args.save_mask:
            draw_img = model.show_result(
                frame,
                result,
                palette=get_palette(args.palette),
                show=False,
                opacity=1)
            base_dir = 't1mask'
            if not os.path.exists(base_dir):
                os.makedirs(base_dir)
            result_path = base_dir + image
            cv2.imwrite(result_path, draw_img)
        else:
            draw_img = model.show_result(
                frame,
                result,
                palette=get_palette(args.palette),
                show=False,
                opacity=args.opacity)
            base_dir = 't1save'
            if not os.path.exists(base_dir):
                os.makedirs(base_dir)
            result_path = base_dir + image
            cv2.imwrite(result_path, draw_img)


if __name__ == '__main__':
    main()
