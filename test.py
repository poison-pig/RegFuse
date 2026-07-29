import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from RegFuse_dataset import RegFuse_dataset
from utils import YCrCb2RGB
from RegFuse import RegFuse
from decoder import FusionDecoder
from PIL import Image
import torch.nn.functional as F
import kornia

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = "./output/MSRS/"
    os.makedirs(save_dir, exist_ok=True)

    model = RegFuse().to(device)
    model_path = "./check/unreg.pth"
    model.load_state_dict( torch.load(model_path) )
    model.eval()

    fuse_model = FusionDecoder().to(device)
    fuse_model_path = "./check/fuse.pth"
    fuse_model.load_state_dict(torch.load(fuse_model_path))
    fuse_model.eval()

    test_dataset = RegFuse_dataset("test")
    print("the training dataset is length:{}".format(test_dataset.length))
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    test_tqdm = tqdm(test_loader, total=len(test_loader))


    with torch.no_grad():
        for vis_y_warp, cb, cr, ir_image,name, h ,w,flag in test_tqdm:

            vis_y_warp = vis_y_warp.to(device)
            cb = cb.to(device)
            cr = cr.to(device)
            ir = ir_image.to(device)

            S_ir, S_vi, U_ir, U_vi, re_ir, re_vi, flow, re_Sir, re_Svi, re_Uir, re_Uvi = model(ir=ir, vi=None, warp=vis_y_warp)
            unwarped = warp_with_normalized_flow(vis_y_warp, flow)
            cb = warp_with_normalized_flow(cb, flow)
            cr = warp_with_normalized_flow(cr, flow)

            S_ir, S_vi, U_ir, U_vi, re_ir, re_vi, flow, re_Sir, re_Svi, re_Uir, re_Uvi = model(ir=ir, vi=None,  warp=unwarped)

            F_ir = torch.cat([S_ir, U_ir], dim=1)
            F_vi_corr = torch.cat([S_vi, U_vi], dim=1)
            fused_out = fuse_model(F_ir, F_vi_corr)

            rgb_fused_image = YCrCb2RGB(fused_out[0], cb[0], cr[0])

            if flag == 0:
                rgb_fused_image = transforms.ToPILImage()(rgb_fused_image)
            else:
                rgb_fused_image = transforms.ToPILImage()(rgb_fused_image).resize((w, h), resample=Image.BICUBIC)

            rgb_fused_image.save(save_dir + name[0] )


def warp_with_normalized_flow(img, flow_norm):

    B, C, H, W = img.shape
    grid = kornia.utils.create_meshgrid(H, W, normalized_coordinates=True)
    grid = grid.to(img.device)
    flow_norm = flow_norm.permute(0, 2, 3, 1)
    new_grid = grid + flow_norm
    warped = F.grid_sample(img, new_grid, mode='bilinear', padding_mode='border', align_corners=True)
    return warped



if __name__ == "__main__":
    main()








