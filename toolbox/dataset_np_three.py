"# -- coding: UTF-8 --"
import numpy as np
import torch
import torchvision.transforms.functional as TF
from skimage import io
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision
from PIL import Image
import glob

from toolbox.datasets.augmentations import Resize, Compose, ColorJitter, RandomHorizontalFlip, RandomCrop, RandomScale, \
    RandomRotation, RandomVerticalFlip


class ChangeDatasetNumpy(Dataset):
    """ChangeDataset Numpy Pickle Dataset"""

    def __init__(self, files, mode, do_aug=True):

        image_path1 = glob.glob(files + '/RGB' + '/*.png')
        image_path1.sort()
        self.image_path1 = image_path1
        image_path2 = glob.glob(files + '/T' + '/*.png')
        image_path2.sort()
        self.image_path2 = image_path2
        target = glob.glob(files + '/labels' + '/*.png')
        target.sort()
        self.target = target
        dir = files.split("/")[-1]
        # binary_mask_path = glob.glob(files + '/binary_mask' + '/*.png')
        # binary_mask_path.sort()
        # self.binary_mask_path = binary_mask_path


        # label_edge
        # target_edge = glob.glob(files + '/edge' + '/*.png')
        # target_edge.sort()
        # self.target_edge = target_edge
        target_edge_mask = glob.glob(files + '/edge_mask' + '/*.png')
        target_edge_mask.sort()
        self.target_edge_mask = target_edge_mask
        self.im_to_tensor = transforms.Compose([
            transforms.ToTensor(),
            # transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        self.dp_to_tensor = transforms.Compose([
            transforms.ToTensor(),
            # transforms.Normalize([0.449, 0.449, 0.449], [0.226, 0.226, 0.226]),
        ])
        # self.transform = transform
        self.aug = Compose([
            ColorJitter(
                brightness=0.5,
                contrast=0.5,
                saturation=0.5),
            RandomHorizontalFlip(0.5),
            # RandomVerticalFlip(0.5),
            RandomScale((0.5, 2.0)),
            # RandomRotation((0, 30)),

            RandomCrop((480, 640), pad_if_needed=True),
            # Resize((256, 256))
        ])
        self.resize = Resize((480, 640))
        self.mode = mode
        self.do_aug = do_aug
        # if 'class_weight' == 'enet':
        self.class_weight = np.array(
                [1.5105, 16.6591, 29.4238, 34.6315, 40.0845, 41.4357, 47.9794, 45.3725, 44.9000])
        self.binary_class_weight = np.array([1.5121, 10.2388])
        # elif 'class_weight' == 'median_freq_balancing':
        #     self.class_weight = np.array(
        #         [0.0118, 0.2378, 0.7091, 1.0000, 1.9267, 1.5433, 0.9057, 3.2556, 1.0686])
        #     self.binary_class_weight = np.array([0.5454, 6.0061])


    def __len__(self):
        # return len(self.data_dict)
        assert len(self.image_path1) == len(self.image_path2)
        return len(self.image_path1)

    def __getitem__(self, idx):
        images1 = Image.open(self.image_path1[idx])
        images2 = Image.open(self.image_path2[idx]).convert('RGB')
        # vi_Y = self.imread(self.image_path1[idx])
        # T = self.imread(self.image_path2[idx])
        # images2 = Image.open(self.image_path2[idx])


        mask = Image.open(self.target[idx])

        # img = Image.open('2.jpg')
        # mask = mask.convert('L')
        # edge = Image.open(self.target_edge[idx])
        edge_mask = Image.open(self.target_edge_mask[idx])
        # binary_mask = Image.open(self.binary_mask_path[idx])

        # sample = {'reference': images1, 'test': images2, 'label': mask, 'label_edge': mask_edge , 'SP_reference':SuperPixels_images1 , 'SP_test':SuperPixels_images2}
        # sample = {'reference': images1, 'test': images2, 'label': mask, 'label_edge': mask_edge }
        # sample = {'image': images1, 'X': images2, 'label': mask, 'edge':edge, 'edge_mask':edge_mask, 'vi_Y':vi_Y, 'T':T}
        sample = {'image': images1, 'X': images2, 'label': mask,  'edge_mask': edge_mask}
        # for t in self.transform.transforms:
        if self.mode in ['train'] and self.do_aug:  # 只对训练集增强
            sample = self.aug(sample)
        # else:
        #     sample = self.resize(sample)
        sample['image'] = self.im_to_tensor(sample['image'])
        a=sample['image'].numpy()
        # b=np.array2string(a, precision=10, floatmode='fixed')
        sample['X'] = self.dp_to_tensor(sample['X'])
        b=sample['X'].numpy()
        sample['label'] = torch.from_numpy(np.asarray(sample['label'], dtype=np.int64)).long()
        # sample['edge'] = torch.from_numpy(np.asarray(sample['edge'], dtype=np.int64)).long()
        # sample['edge'] = torch.from_numpy(np.asarray(sample['edge'], dtype=np.int64)).long()
        sample['edge_mask'] = torch.from_numpy(np.asarray(sample['edge_mask'], dtype=np.int64) / 255.).long()
        # sample['binary_mask'] = torch.from_numpy(np.asarray(sample['binary_mask'], dtype=np.int64) / 255.).long()
        # sample['label_path'] = image_path.strip().split('/')[-1] + '.png'  # 后期保存预测图时的文件名和label文件名一致
        return sample

    @staticmethod
    def imread(path, label=False, vis_flage=True):
        if label:
            img = Image.open(path)
            im_ts = TF.to_tensor(img).unsqueeze(0) * 255
        else:
            if vis_flage:  ## visible images; RGB channel
                img = Image.open(path).convert('RGB')
                im_ts = TF.to_tensor(img)
            else:  ## infrared images single channel
                img = Image.open(path).convert('L')
                im_ts = TF.to_tensor(img)
        return im_ts


def cmap(self):
    return [
        (0, 0, 0),  # unlabelled
        (64, 0, 128),  # car
        (64, 64, 0),  # person
        (0, 128, 192),  # bike
        (0, 0, 192),  # curve
        (128, 128, 0),  # car_stop
        (64, 64, 128),  # guardrail
        (192, 128, 128),  # color_cone
        (192, 64, 0),  # bump
        ]