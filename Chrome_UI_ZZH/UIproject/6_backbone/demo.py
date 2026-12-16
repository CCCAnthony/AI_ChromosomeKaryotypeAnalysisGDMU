# 
# demo.py 
# 
import argparse
import os
import numpy as np

from modeling.deeplab import *
from dataloaders import custom_transforms as tr
from PIL import Image
from torchvision import transforms
from dataloaders.utils import *
from torchvision.utils import make_grid, save_image
from torchvision.transforms import ToPILImage
from dataloaders.datasets.utils import decode_seg_map_sequence, Colorize

from nets.unetplus import ResNext50UnetPlus


def main():
    parser = argparse.ArgumentParser(description="PyTorch DeeplabV3Plus Training")
    parser.add_argument('--in-path', type=str, default='../Processed_1/RESULTS/', help='image to test')
    parser.add_argument('--out-path', type=str, default="../Processed_1/img_out/", help='mask image to save')
    parser.add_argument('--backbone', type=str, default='resnet',
                        choices=['resnet', 'xception', 'drn', 'mobilenet'],
                        help='backbone name (default: resnet)')
    parser.add_argument('--ckpt', type=str, default='run/cityscapes/deeplab-resnet/model_best.pth',
                        help='saved model')
    parser.add_argument('--out-stride', type=int, default=16,
                        help='network output stride (default: 8)')
    parser.add_argument('--no-cuda', action='store_true', default=True,
                        help='disables CUDA training')
    parser.add_argument('--gpu-ids', type=str, default='0',
                        help='use which gpu to train, must be a \
                        comma-separated list of integers only (default=0)')
    parser.add_argument('--dataset', type=str, default='pascal',
                        choices=['pascal', 'coco', 'cityscapes'],
                        help='dataset name (default: pascal)')
    parser.add_argument('--crop-size', type=int, default=256,
                        help='crop image size')
    parser.add_argument('--sync-bn', type=bool, default=None,
                        help='whether to use sync bn (default: auto)')
    parser.add_argument('--freeze-bn', type=bool, default=False,
                        help='whether to freeze bn parameters (default: False)')

    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    if args.cuda:
        try:
            args.gpu_ids = [int(s) for s in args.gpu_ids.split(',')]
        except ValueError:
            raise ValueError('Argument --gpu_ids must be a comma-separated list of integers only')

    if args.sync_bn is None:
        if args.cuda and len(args.gpu_ids) > 1:
            args.sync_bn = True
        else:
            args.sync_bn = False

    model = ResNext50UnetPlus(num_class=2, )

    ckpt = torch.load(args.ckpt, map_location='cpu')
    model.load_state_dict(ckpt['state_dict'])

    # composed_transforms = transforms.Compose([tr.FixScaleCrop(crop_size=args.crop_size),
    composed_transforms = transforms.Compose([
        tr.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        tr.ToTensor()])
    imgs = os.listdir(args.in_path)
    for jpg in imgs:
        old_img = Image.open(args.in_path + '/' + jpg)
        orininal_h = np.array(old_img).shape[0]
        orininal_w = np.array(old_img).shape[1]
        # old_img = old_img.resize((512,512))
        im = image = old_img
        # orininal_h = np.array(image).shape[0]
        # orininal_w = np.array(image).shape[1]
        # image = image.resize((args.crop_size,args.crop_size))
        target = Image.open(args.in_path + '/' + jpg)

        # image = Image.open(image).convert('RGB')
        # target = Image.open(image).convert('L')
        sample = {'image': image, 'label': target}
        tensor_in = composed_transforms(sample)['image'].unsqueeze(0)

        model.eval()
        if args.cuda:
            image = image.cuda()
        with torch.no_grad():
            output = model(tensor_in)

        pre_colors = Colorize()(torch.max(output, 1)[1].detach().cpu().byte())
        # save
        for i in range(pre_colors.shape[0]):
            label_name = args.out_path

            pre_color_image = ToPILImage()(pre_colors[i])
            # pre_color_image=pre_color_image.resize((orininal_w,orininal_h))  # pre_colors.dtype = float64
            # pre_color_image=pre_color_image.resize((orininal_w,orininal_h))
            pre_color_image.save(args.out_path + '/' + jpg)
            image = Image.blend(im, pre_color_image, 0.5)

            # print(jpg.split('.')[0])
            image.save(args.out_path + jpg.split('.')[0] + '.png')

        # save_image(grid_image, args.out_path)


if __name__ == "__main__":
    main()
