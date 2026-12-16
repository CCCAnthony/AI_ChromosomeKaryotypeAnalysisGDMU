# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser

from mmseg.apis import inference_segmentor, init_segmentor, show_result_pyplot
from mmseg.core.evaluation import get_palette


def main():
    parser = ArgumentParser()
    parser.add_argument('--img', default='data/cus/img_dir/train/0_44..jpg', help='Image file')
    parser.add_argument('--config',
                        default='/media/hdd/wp/mmsegmentationbeijing/work_dirs/segformer_mit-b3_8x1_1024x1024_160k_cityscapes/segformer_mit-b3_8x1_1024x1024_160k_cityscapes.py',
                        help='Config file')
    parser.add_argument('--checkpoint', default='work_dirs/segformer_mit-b3_8x1_1024x1024_160k_cityscapes/latest.pth',
                        help='Checkpoint file')
    parser.add_argument('--out-file', default='result/', help='Path to output file')
    parser.add_argument(
        '--show-dir', default='result', help='directory where painted images will be saved')
    parser.add_argument(
        '--work-dir',
        help=('if specified, the evaluation metric results will be dumped'
              'into the directory as json'))
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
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
    result = inference_segmentor(model, args.img)
    # show the results
    show_result_pyplot(
        model,
        args.img,
        result,
        get_palette(args.palette),
        opacity=0.5,
        out_file=args.out_file)


if __name__ == '__main__':
    main()
