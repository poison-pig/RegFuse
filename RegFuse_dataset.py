from torch.utils.data.dataset import Dataset
from torchvision import transforms
from PIL import Image
import glob
import os
from utils import RGB2YCrCb
import numpy as np
import torch

def prepare_data_path(dataset_path):
    filenames = os.listdir(dataset_path)
    data_dir = dataset_path
    data = glob.glob(os.path.join(data_dir, "*.jpg"))
    data.extend(glob.glob(os.path.join(data_dir, "*.tif")))
    data.extend(glob.glob(os.path.join(data_dir, "*.npy")))
    data.extend(glob.glob((os.path.join(data_dir, "*.png"))))
    data.sort()
    filenames.sort()
    return data, filenames

to_tensor = transforms.Compose([transforms.ToTensor()])

class RegFuse_dataset(Dataset):
    def __init__(self, split):
        super(RegFuse_dataset, self).__init__()
        assert split in ['train', 'eval', 'test'], 'split must be "train"|"eval"|"test"'
        self.transform = to_tensor

        if split == 'train':
            dir_vis = 'Data/train/vi'
            dir_vis_mask = 'Data/train/vi_mask'

            dir_ir = 'Data/train/ir'
            dir_ir_mask = 'Data/train/ir_mask'

            dir_ir_warp = 'Data/train/ir_warped'
            dir_vi_warp = 'Data/train/vi_warped'

            dir_npy = 'Data/train/ir_npy'
            dir_fused = 'Data/train/restored'

            self.filepath_vis, self.filenames_vis = prepare_data_path(dir_vis)
            self.filepath_vis_mask, self.filenames_vis_mask = prepare_data_path(dir_vis_mask)

            self.filepath_ir, self.filenames_ir = prepare_data_path(dir_ir)
            self.filepath_ir_mask, self.filenames_ir_mask = prepare_data_path(dir_ir_mask)

            self.filepath_ir_warp, self.filenames_ir_warp = prepare_data_path(dir_ir_warp)
            self.filepath_vi_warp, self.filenames_vi_warp = prepare_data_path(dir_vi_warp)

            self.filepath_npy, self.filenames_npy = prepare_data_path(dir_npy)
            self.filepath_fused, self.filenames_fused = prepare_data_path(dir_fused)

            self.split = split
            self.length = min(len(self.filenames_vis), len(self.filenames_ir))

        elif split == 'eval':
            dir_vis = 'Data/MSRS/vi'
            dir_vis_mask = 'Data/MSRS/vi_mask'

            dir_ir = 'Data/MSRS/ir'
            dir_ir_mask = 'Data/MSRS/ir_mask'

            dir_ir_warp = 'Data/MSRS/ir_warped'
            dir_vi_warp = 'Data/MSRS/vi_warped'

            dir_npy = 'Data/MSRS/ir_npy'
            dir_fused = 'Data/eval/restored'

            self.filepath_vis, self.filenames_vis = prepare_data_path(dir_vis)
            self.filepath_vis_mask, self.filenames_vis_mask = prepare_data_path(dir_vis_mask)

            self.filepath_ir, self.filenames_ir = prepare_data_path(dir_ir)
            self.filepath_ir_mask, self.filenames_ir_mask = prepare_data_path(dir_ir_mask)

            self.filepath_ir_warp, self.filenames_ir_warp = prepare_data_path(dir_ir_warp)
            self.filepath_vi_warp, self.filenames_vi_warp = prepare_data_path(dir_vi_warp)

            self.filepath_npy, self.filenames_npy = prepare_data_path(dir_npy)
            self.filepath_fused, self.filenames_fused = prepare_data_path(dir_fused)

            self.split = split
            self.length = min(len(self.filenames_vis), len(self.filenames_ir))

        elif split == 'test':
            dir_vis = "Data/MSRS/vi_warped"
            dir_ir = "Data/MSRS/ir"

            self.filepath_vis, self.filenames_vis = prepare_data_path(dir_vis)
            self.filepath_ir, self.filenames_ir = prepare_data_path(dir_ir)
            self.split = split
            self.length = min(len(self.filenames_vis), len(self.filenames_ir))

    def __getitem__(self, index):
        if self.split=='train':
            vis_path = self.filepath_vis[index]
            vis_path_mask = self.filepath_vis_mask[index]
            ir_path = self.filepath_ir[index]
            ir_path_mask = self.filepath_ir_mask[index]

            ir_warp_path = self.filepath_ir_warp[index]
            vi_warp_path = self.filepath_vi_warp[index]
            npy_path = self.filepath_npy[index]
            fused_path = self.filepath_fused[index]

            vis = self.transform(Image.open(vis_path))
            vis_y, vis_cr, vis_cb = RGB2YCrCb(vis)
            vis_mask = self.transform(Image.open(vis_path_mask).convert('L'))

            ir = self.transform(Image.open(ir_path).convert('L'))
            ir_mask = self.transform(Image.open(ir_path_mask).convert('L'))

            ir_warp = self.transform(Image.open(ir_warp_path).convert('L'))
            vi_warp = self.transform(Image.open(vi_warp_path))
            vi_warp_y, vi_warp_cr, vi_warp_cb = RGB2YCrCb(vi_warp)

            npy = torch.from_numpy(np.load(npy_path)).float()

            fused = self.transform(Image.open(fused_path))
            fused_y, fused_cr, fused_cb = RGB2YCrCb(fused)

            return vis_y, ir, vis_mask, ir_mask, npy, ir_warp, vi_warp_y

        elif self.split == 'eval':
            vis_path = self.filepath_vis[index]
            vis_path_mask = self.filepath_vis_mask[index]
            ir_path = self.filepath_ir[index]
            ir_path_mask = self.filepath_ir_mask[index]
            ir_warp_path = self.filepath_ir_warp[index]
            vi_warp_path = self.filepath_vi_warp[index]
            npy_path = self.filepath_npy[index]
            fused_path = self.filepath_fused[index]

            vis = self.transform(Image.open(vis_path))
            vis_y, vis_cr, vis_cb = RGB2YCrCb(vis)
            vis_mask = self.transform(Image.open(vis_path_mask).convert('L'))

            ir = self.transform(Image.open(ir_path).convert('L'))
            ir_mask = self.transform(Image.open(ir_path_mask).convert('L'))

            ir_warp = self.transform(Image.open(ir_warp_path).convert('L'))
            vi_warp = self.transform(Image.open(vi_warp_path))
            vi_warp_y, vi_warp_cr, vi_warp_cb = RGB2YCrCb(vi_warp)

            npy = torch.from_numpy(np.load(npy_path)).float()
            name = self.filenames_vis[index]

            fused = self.transform(Image.open(fused_path))
            fused_y, fused_cr, fused_cb = RGB2YCrCb(fused)

            return vis_y, vis_cr, vis_cb, ir, vis_mask, ir_mask, npy, ir_warp, vi_warp_y, name

        elif self.split=='test':
            vis_path = self.filepath_vis[index]
            ir_path = self.filepath_ir[index]

            # image_vis = self.transform(Image.open(vis_path))
            # image_ir = self.transform(Image.open(ir_path).convert('L'))
            # vis_y_image, vis_cb_image, vis_cr_image = RGB2YCrCb(image_vis)

            name = self.filenames_vis[index]

            w = Image.open(vis_path).width  # 图片的宽
            h = Image.open(vis_path).height  # 图片的高

            if (((w // 2) // 2) // 2) * 8 == w and (((h // 2) // 2) // 2) * 8 == h:
                flag = 0
                image_vis = self.transform(Image.open(vis_path))
                image_ir = self.transform(Image.open(ir_path).convert('L'))
                vis_y_image, vis_cb_image, vis_cr_image = RGB2YCrCb(image_vis)

            else:
                flag = 1
                image_vis = self.transform(Image.open(vis_path).resize((640, 480), resample=Image.BICUBIC))
                image_ir = self.transform(Image.open(ir_path).convert('L').resize((640, 480), resample=Image.BICUBIC))
                vis_y_image, vis_cb_image, vis_cr_image = RGB2YCrCb(image_vis)





            return vis_y_image, vis_cb_image, vis_cr_image, image_ir,name, h ,w,flag

    def __len__(self):
        return self.length


















