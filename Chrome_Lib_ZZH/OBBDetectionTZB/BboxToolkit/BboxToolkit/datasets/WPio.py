import os
import time
import os.path as osp
import xml.etree.ElementTree as ET
import numpy as np
import math
from PIL import Image
from multiprocessing import Pool
from functools import partial

from .misc import get_classes, img_exts
from ..transforms import bbox2type


def load_wp_hbb(img_dir, ann_dir=None, classes=None, nproc=10):
    return load_wp(img_dir, ann_dir, classes, 'hbb', nproc)


def load_wp_obb(img_dir, ann_dir=None, classes=None, nproc=10):
    return load_wp(img_dir, ann_dir, classes, 'obb', nproc)


def load_wp(img_dir, ann_dir=None, classes=None, xmltype='obb', nproc=10):
    assert xmltype in ['hbb', 'obb']
    assert osp.isdir(img_dir), f'The {img_dir} is not an existing dir!'
    assert ann_dir is None or osp.isdir(ann_dir), f'The {ann_dir} is not an existing dir!'
    classes = get_classes('WP' if classes is None else classes)
    cls2lbl = {cls: i for i, cls in enumerate(classes)}

    contents = []
    print(f'Starting loading WP {xmltype} dataset information.')
    start_time = time.time()
    _load_func = partial(_load_wp_single,
                         img_dir=img_dir,
                         ann_dir=ann_dir,
                         cls2lbl=cls2lbl,
                         xmltype=xmltype)
    # print(img_dir)
    if nproc > 1:
        pool = Pool(nproc)
        contents = pool.map(_load_func, os.listdir(img_dir))
        pool.close()
    else:
        contents = list(map(_load_func, os.listdir(img_dir)))
    contents = [c for c in contents if c is not None]
    end_time = time.time()
    print(f'Finishing loading WP {xmltype}, get {len(contents)} images,',
          f'using {end_time-start_time:.3f}s.')

    return contents, classes


def _load_wp_single(imgfile, img_dir, ann_dir, cls2lbl, xmltype):
    img_id, ext = osp.splitext(imgfile)
    if ext not in img_exts:
        return None

    xmlfile = None if ann_dir is None else osp.join(ann_dir, img_id+'.xml')
    #print(xmlfile)
    _load_func = _load_wp_hbb_xml if xmltype == 'hbb' else \
            _load_wp_obb_xml
    content = _load_func(xmlfile, cls2lbl)

    if not ('width' in content and 'height' in content):
        imgpath = osp.join(img_dir, imgfile)
        size = Image.open(imgpath).size
        content.update(dict(width=size[0], height=size[1]))
    content.update(dict(filename=imgfile, id=img_id))
    return content


def _load_wp_hbb_xml(xmlfile, cls2lbl):
    content, bboxes, labels = dict(), list(), list()
    if xmlfile is None:
        pass
    elif not osp.isfile(xmlfile):
        print(f"Can't find {xmlfile}, treated as empty xmlfile")
    else:
        tree = ET.parse(xmlfile)
        root = tree.getroot()
        

        size = root.find('size')
        if size is not None:
            content['width'] = int(size.find('width').text)
            content['height'] = int(size.find('height').text)

        for obj in root.findall('object'):
            cls = obj.find('name').text.lower()
            if cls not in cls2lbl:
                continue
            labels.append(cls2lbl[cls])
            
            bnd_box = obj.find('bndbox')
            bboxes.append([
                float(bnd_box.find('xmin').text),
                float(bnd_box.find('ymin').text),
                float(bnd_box.find('xmax').text),
                float(bnd_box.find('ymax').text)
            ])

    bboxes = np.array(bboxes, dtype=np.float32) if bboxes \
            else np.zeros((0, 4), dtype=np.float32)
    labels = np.array(labels, dtype=np.int64) if labels \
            else np.zeros((0, ), dtype=np.int64)
    anns = dict(bboxes=bboxes, labels=labels)
    content['ann'] = anns
    return content


def _load_wp_obb_xml(xmlfile, cls2lbl):
    content, bboxes, labels = dict(), list(), list()
    if xmlfile is None:
        pass
    elif not osp.isfile(xmlfile):
        print(f"Can't find {xmlfile}, treated as empty xmlfile")
    else:
        tree = ET.parse(xmlfile)
        root = tree.getroot()
        

        size = root.find('size')
        if size is not None:
            content['width'] = int(size.find('width').text)
            content['height'] = int(size.find('height').text)  

        for obj in root.findall('object'):
            cls = obj.find('name').text.lower()
            # cls2lbl:{'WP':'1'}
            if cls not in ['1']:
                continue
            labels.append('0')

            bnd_box = obj.find('robndbox')

            ang = float(bnd_box.find('angle').text)
            bboxes.append([
                float(bnd_box.find('cx').text),
                float(bnd_box.find('cy').text),
                float(bnd_box.find('w').text),
                float(bnd_box.find('h').text),
                float(bnd_box.find('angle').text)-math.pi/2
            ])

            # print(float(bnd_box.find('angle').text))
            
#     if
    
    bboxes = np.array(bboxes, dtype=np.float32) if bboxes \
            else np.zeros((0, 5), dtype=np.float32)
    labels = np.array(labels, dtype=np.int64) if labels \
            else np.zeros((0, ), dtype=np.int64)
    
   # print(bboxes, labels)
#     bboxes = bbox2type(bboxes, 'obb')
    ctr, wh, theta = np.split(bboxes, (2, 4), axis=1)
    
    wh = np.maximum(wh, 1)
 
    bboxes = np.concatenate([ctr, wh, theta], axis=1)
    # print(bboxes)
 
    anns = dict(bboxes=bboxes, labels=labels)
    #print(anns)
    content['ann'] = anns
    return content
# def _load_hrsc_xml(xmlfile, img_keys=dict(), obj_keys=dict()):
#     hbboxes, bboxes, diffs = list(), list(), list()
#     content = {k: None for k in img_keys}
#     ann = {k: [] for k in obj_keys}
#     if xmlfile is None:
#         pass
#     elif not osp.isfile(xmlfile):
#         print(f"Can't find {xmlfile}, treated as empty xmlfile")
#     else:
#         tree = ET.parse(xmlfile)
#         root = tree.getroot()

#         content['width'] = int(root.find('Img_SizeWidth').text)
#         content['height'] = int(root.find('Img_SizeHeight').text)
#         for k, xml_k in img_keys.items():
#             node = root.find(xml_k)
#             value = None if node is None else node.text
#             content[k] = value

#         objects = root.find('HRSC_Objects')
#         for obj in objects.findall('HRSC_Object'):
#             hbboxes.append([
#                 float(obj.find('box_xmin').text),
#                 float(obj.find('box_ymin').text),
#                 float(obj.find('box_xmax').text),
#                 float(obj.find('box_ymax').text)
#             ])
#             bboxes.append([
#                 float(obj.find('mbox_cx').text),
#                 float(obj.find('mbox_cy').text),
#                 float(obj.find('mbox_w').text),
#                 float(obj.find('mbox_h').text),
#                 -float(obj.find('mbox_ang').text)
#             ])
#             diffs.append(
#                 int(obj.find('difficult').text))

#             for k, xml_k in obj_keys.items():
#                 node = obj.find(xml_k)
#                 value = None if node is None else node.text
#                 ann[k].append(value)

#     hbboxes = np.array(hbboxes, dtype=np.float32) if hbboxes \
#             else np.zeros((0, 4), dtype=np.float32)
#     bboxes = np.array(bboxes, dtype=np.float32) if bboxes \
#             else np.zeros((0, 5), dtype=np.float32)
#     diffs = np.array(diffs, dtype=np.int64) if diffs \
#             else np.zeros((0, ), dtype=np.int64)
#     labels = np.zeros((bboxes.shape[0], ), dtype=np.int64)

#     ann['hbboxes'] = hbboxes
#     ann['bboxes'] = bboxes
#     ann['diffs'] = diffs
#     ann['labels'] = labels
#     content['ann'] = ann
#     return content