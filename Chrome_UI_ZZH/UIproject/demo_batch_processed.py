import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
import os
from runpy import run_path
from skimage import img_as_ubyte
from collections import OrderedDict
from natsort import natsorted
from glob import glob
import cv2
import argparse

import os
from Deblurring.config import Config

# opt = Config('training.yml')
#
# gpus = ','.join([str(i) for i in opt.GPU])
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = '0,1'
import torch


# torch.backends.cudnn.benchmark = True
# parser = argparse.ArgumentParser(description='Demo MPRNet')
# parser.add_argument('--input_dir', default='./Processed_1/Demo_Batch_Processed/', type=str, help='Input images')
# parser.add_argument('--result_dir', default='./Processed_1/deblurring/', type=str, help='Directory for results')
# parser.add_argument('--task', default='Deblurring', required=False, type=str, help='Task to run',
#                     choices=['Deblurring', 'Denoising', 'Deraining'])
#
# args = parser.parse_args()


def save_img(filepath, img):
    cv2.imwrite(filepath, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def load_checkpoint(model, weights):
    checkpoint = torch.load(weights)
    try:
        model.load_state_dict(checkpoint["state_dict"])
    except:
        state_dict = checkpoint["state_dict"]
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:]  # remove `module.`
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict)


def main():
    opt = Config('training.yml')

    gpus = ','.join([str(i) for i in opt.GPU])
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    # os.environ["CUDA_VISIBLE_DEVICES"] = '0,1'

    # if torch.cuda.device_count() >= 5:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = '0,1,2,3,4'
    # elif torch.cuda.device_count() == 4:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = '0,1,2,3'
    # elif torch.cuda.device_count() == 3:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = '0,1,2'
    # elif torch.cuda.device_count() == 2:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = '0,1'
    # elif torch.cuda.device_count() == 1:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = '0'

    torch.backends.cudnn.benchmark = True
    parser = argparse.ArgumentParser(description='Demo MPRNet')
    parser.add_argument('--input_dir', default='./Processed_1/Demo_Batch_Processed/', type=str, help='Input images')
    parser.add_argument('--result_dir', default='./Processed_1/deblurring/', type=str, help='Directory for results')
    parser.add_argument('--task', default='Deblurring', required=False, type=str, help='Task to run',
                        choices=['Deblurring', 'Denoising', 'Deraining'])

    args = parser.parse_args()

    task = args.task
    inp_dir = args.input_dir
    out_dir = args.result_dir
    print(inp_dir, out_dir, task)
    os.makedirs(out_dir, exist_ok=True)

    files = natsorted(glob(os.path.join(inp_dir, '*.jpg'))
                      + glob(os.path.join(inp_dir, '*.JPG'))
                      + glob(os.path.join(inp_dir, '*.png'))
                      + glob(os.path.join(inp_dir, '*.PNG')))

    if len(files) == 0:
        raise Exception(f"No files found at {inp_dir}")

    # Load corresponding model architecture and weights
    load_file = run_path(os.path.join(task, "MPRNet.py"))
    device_ids = [i for i in range(torch.cuda.device_count())]
    model = load_file['MPRNet']()

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model, device_ids=device_ids)
        device = torch.device("cuda:0")
        model.to(device)
        print("\n\nLet's use", torch.cuda.device_count(), "GPUs!\n\n")
    else:
        model.cuda()

    # weights = os.path.join(task, "pretrained_models", "model_"+task.lower()+".pth")
    weights = os.path.join(task, "pretrained_models", "model_best" + ".pth")
    load_checkpoint(model, weights)
    model.eval()

    img_multiple_of = 8

    for file_ in files:
        img = Image.open(file_).convert('RGB')
        input_ = TF.to_tensor(img).unsqueeze(0).cuda()

        # Pad the input if not_multiple_of 8 --------------------------填充
        h, w = input_.shape[2], input_.shape[3]
        H, W = ((h + img_multiple_of) // img_multiple_of) * img_multiple_of, (
                (w + img_multiple_of) // img_multiple_of) * img_multiple_of
        padh = H - h if h % img_multiple_of != 0 else 0
        padw = W - w if w % img_multiple_of != 0 else 0
        input_ = F.pad(input_, (0, padw, 0, padh), 'reflect')

        with torch.no_grad():
            restored = model(input_)
        restored = restored[0]
        restored = torch.clamp(restored, 0, 1)

        # Unpad the output
        restored = restored[:, :, :h, :w]

        restored = restored.permute(0, 2, 3, 1).cpu().detach().numpy()
        restored = img_as_ubyte(restored[0])

        f = os.path.splitext(os.path.split(file_)[-1])[0]
        save_img((os.path.join(out_dir, f + '.jpg')), restored)
    # if len(device_ids) > 1:
    #     model = nn.DataParallel(model, device_ids=device_ids)
    print(f"Files saved at {out_dir}")


if __name__ == '__main__':
    main()
