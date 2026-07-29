import torch
from torch import nn
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pytorch_msssim
ssim_loss = pytorch_msssim.msssim
from torchvision import transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def gradient(input):
    """  求图像梯度, sobel算子  """
    filter1 = nn.Conv2d(kernel_size=3, in_channels=1, out_channels=1, bias=False, padding=1, stride=1)
    filter2 = nn.Conv2d(kernel_size=3, in_channels=1, out_channels=1, bias=False, padding=1, stride=1)
    filter1.weight.data = torch.tensor([
        [-1., 0., 1.],
        [-2., 0., 2.],
        [-1., 0., 1.]
    ]).reshape(1, 1, 3, 3).to(device)
    filter2.weight.data = torch.tensor([
        [1., 2., 1.],
        [0., 0., 0.],
        [-1., -2., -1.]
    ]).reshape(1, 1, 3, 3).to(device)
    g1 = filter1(input)
    g2 = filter2(input)
    image_gradient = torch.abs(g1) + torch.abs(g2)
    return image_gradient


def clamp(value, min=0., max=1.0):
    """  将像素值强制约束在[0,1], 以免出现异常斑点 """
    return torch.clamp(value, min=min, max=max)

def RGB2YCrCb(rgb_image):
    """ 将RGB格式转换为YCrCb格式 """
    R = rgb_image[0:1]
    G = rgb_image[1:2]
    B = rgb_image[2:3]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5
    Y = clamp(Y)
    Cr = clamp(Cr)
    Cb = clamp(Cb)
    return Y, Cr, Cb


def YCrCb2RGB(Y, Cr, Cb):
    """ 将YcrCb格式转换为RGB格式 """
    ycrcb = torch.cat([Y, Cr, Cb], dim=0)
    C, W, H = ycrcb.shape
    im_flat = ycrcb.reshape(3, -1).transpose(0, 1)
    mat = torch.tensor(
        [[1.0, 1.0, 1.0], [1.403, -0.714, 0.0], [0.0, -0.344, 1.773]]
    ).to(Y.device)
    bias = torch.tensor([0.0 / 255, -0.5, -0.5]).to(Y.device)
    temp = (im_flat + bias).mm(mat)
    out = temp.transpose(0, 1).reshape(C, W, H)
    out = clamp(out)
    return out



def save_tensor_as_image(tensor, save_path):
    """   将 tensor (B,1,H,W) 或 (1,H,W) 或 (H,W) 保存为灰度图像  """
    tensor = tensor.detach().cpu()
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0).squeeze(0)  # (1,1,H,W) -> (H,W)
    elif tensor.ndim == 3:
        tensor = tensor.squeeze(0)             # (1,H,W) -> (H,W)

    tensor = tensor.clamp(0, 1).numpy()
    image = Image.fromarray((tensor * 255).astype(np.uint8))
    image.save(save_path)



def save_color_fused_images(fused_y, fused_cr, fused_cb, save_path):
    """
    将 Y, Cb, Cr 三个通道组合成 RGB 彩色图像并保存
    - fused_y, fused_cb, fused_cr: Tensor of shape (B, 1, H, W)
    - image_names: list of image names
    """
    y = fused_y
    cr = fused_cr
    cb = fused_cb
    rgb_fused_image = YCrCb2RGB(y, cr, cb)
    rgb_fused_image = transforms.ToPILImage()(rgb_fused_image)

    rgb_fused_image.save(save_path)




def save_modality_bias_map(modality_weight, save_path):
    """
    将红外 vs 可见光的融合权重，转为红蓝热力图（红=IR，蓝=VI）
    :param modality_weight: Tensor[B,2,H,W]（softmax后的融合权重）
    :param save_path: 输出路径
    """
    assert modality_weight.shape[1] == 2, "Modality weight must have shape [B,2,H,W]"
    ir_weight = modality_weight[0, 0].cpu().numpy()
    vi_weight = modality_weight[0, 1].cpu().numpy()

    # 红蓝图：R = IR强度，B = VI强度
    h, w = ir_weight.shape
    rgb_map = np.zeros((h, w, 3), dtype=np.float32)
    rgb_map[:, :, 0] = ir_weight  # Red channel
    rgb_map[:, :, 2] = vi_weight  # Blue channel

    rgb_map = np.clip(rgb_map, 0, 1)

    plt.imshow(rgb_map)
    plt.axis('off')
    plt.title('Modality Bias (Red=IR, Blue=VI)')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


# 网格变形图 （flow 单位应为像素）
def visualize_grid(flow, save_path, grid_size=20):

    flow = flow.cpu().numpy()
    H, W = flow.shape[1:]
    y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    x_warped = x + flow[0]
    y_warped = y + flow[1]

    # 使用整齐间隔的网格
    h_lines = np.arange(0, H, grid_size)
    v_lines = np.arange(0, W, grid_size)
    if h_lines[-1] != H - 1:
        h_lines = np.append(h_lines, H - 1)
    if v_lines[-1] != W - 1:
        v_lines = np.append(v_lines, W - 1)

    # 去掉多余边界，只保留整齐网格线
    # h_lines = np.arange(0, H - grid_size + 1, grid_size)
    # v_lines = np.arange(0, W - grid_size + 1, grid_size)


    plt.figure(figsize=(6, 6))

    for i in h_lines:
        plt.plot(x_warped[int(i), :], y_warped[int(i), :], color='black', linewidth=0.6)
    for j in v_lines:
        plt.plot(x_warped[:, int(j)], y_warped[:, int(j)], color='black', linewidth=0.6)
    plt.axis('equal')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0, dpi=300)
    plt.close()





def save_fusion_attention_results(
        fused, attn_dict, image_name, output_root):
    """
    保存融合图像 + 注意力图像到对应文件夹

    :param fused: 融合输出，(B,1,H,W)
    :param attn_dict: 注意力字典（DynamicFusionModule 返回）
    :param image_name: 源图像名称，例如 xxx.png
    :param output_root: 输出根目录路径
    """
    base_name = os.path.splitext(os.path.basename(image_name))[0]

    # 文件夹定义
    os.makedirs(f"{output_root}/fused_image", exist_ok=True)
    os.makedirs(f"{output_root}/attention/spatial", exist_ok=True)
    os.makedirs(f"{output_root}/attention/weight_ir", exist_ok=True)
    os.makedirs(f"{output_root}/attention/weight_vi", exist_ok=True)
    os.makedirs(f"{output_root}/attention/channel_bar_ir", exist_ok=True)
    os.makedirs(f"{output_root}/attention/channel_bar_vi", exist_ok=True)
    os.makedirs(f"{output_root}/attention/modality_bias_map", exist_ok=True)

    print(f"Fused image actual tensor shape: {fused[0].shape}")
    # 1. 融合图像
    save_tensor_as_image(fused, f"{output_root}/fused_image/{base_name}.png")

    # 2. 空间注意力
    sa_map = attn_dict['spatial_attention'][0, 0].cpu().numpy()
    plt.imshow(sa_map, cmap='hot')
    plt.axis('off')
    plt.title('Spatial Attention')
    plt.savefig(f"{output_root}/attention/spatial/{base_name}.png", bbox_inches='tight')
    plt.close()

    # 3. IR / VI 模态权重图
    ir_weight = attn_dict['modality_weight'][0, 0].cpu().numpy()
    vi_weight = attn_dict['modality_weight'][0, 1].cpu().numpy()
    for name, data in zip(['weight_ir', 'weight_vi'], [ir_weight, vi_weight]):
        plt.imshow(data, cmap='gray')
        plt.axis('off')
        plt.title(name)
        plt.savefig(f"{output_root}/attention/{name}/{base_name}.png", bbox_inches='tight')
        plt.close()

    # 4. 通道注意力柱状图（128维）
    ch_ir = attn_dict['channel_weight_ir'][0, :, 0, 0].cpu().numpy()
    ch_vi = attn_dict['channel_weight_vi'][0, :, 0, 0].cpu().numpy()
    for name, data in zip(['channel_bar_ir', 'channel_bar_vi'], [ch_ir, ch_vi]):
        plt.figure(figsize=(8, 3))
        plt.bar(np.arange(len(data)), data, color='gray')
        plt.title(name)
        plt.savefig(f"{output_root}/attention/{name}/{base_name}.png", bbox_inches='tight')
        plt.close()



    # 5. 红蓝偏向图（像素偏向 IR 或 VI）
    save_modality_bias_map(
        modality_weight=attn_dict['modality_weight'],
        save_path=f"{output_root}/attention/modality_bias_map/{base_name}.png"
    )


def save_fusion_attention_results_batch(
    fused_batch, vis_cr, vis_cb, attn_dict_batch, image_names, epoch, output_root, flow_batch, reg_build
):
    """
    保存一整个 Batch 的图像及注意力图（每张图不同轮数存入不同文件夹）
    :param fused_batch: Tensor (B, 1, H, W)
    :param attn_dict_batch: dict，每个值为 (B, ...)
    :param image_names: 每个样本的原图名，列表长度为 B
    :param epoch: 当前 epoch 编号
    :param output_root: 输出根目录
    """
    B = fused_batch.size(0)

    for idx in range(B):
        # 去掉扩展名
        base_name = os.path.splitext(os.path.basename(image_names[idx]))[0]
        ep_filename = f"epoch_{epoch}.jpg"

        # 每类图像的路径
        paths = {
            "fused": f"{output_root}/fused_image/{base_name}/{ep_filename}",
            "warp_rebuild": f"{output_root}/warp_rebuild_image/{base_name}/{ep_filename}",
            "spatial": f"{output_root}/attention/spatial/{base_name}/{ep_filename}",
            "weight_ir": f"{output_root}/attention/weight_ir/{base_name}/{ep_filename}",
            "weight_vi": f"{output_root}/attention/weight_vi/{base_name}/{ep_filename}",
            "channel_bar_ir": f"{output_root}/attention/channel_bar_ir/{base_name}/{ep_filename}",
            "channel_bar_vi": f"{output_root}/attention/channel_bar_vi/{base_name}/{ep_filename}",
            "modality_bias_map": f"{output_root}/attention/modality_bias_map/{base_name}/{ep_filename}",
            "flow_grid": f"{output_root}/flow_grid/{base_name}/{ep_filename}",
        }

        # 确保所有目录存在
        for p in paths.values():
            os.makedirs(os.path.dirname(p), exist_ok=True)

        # 1. 保存重建图像，融合图像
        save_tensor_as_image(reg_build[idx], paths["warp_rebuild"])

        save_color_fused_images(fused_batch[idx], vis_cr[idx], vis_cb[idx],paths["fused"])

        # 2. 空间注意力
        sa_map = attn_dict_batch["spatial_attention"][idx, 0].cpu().numpy()
        plt.imshow(sa_map, cmap="hot")
        plt.axis("off")
        plt.title("Spatial Attention")
        plt.savefig(paths["spatial"])
        plt.close()

        # 3. 模态融合权重图（红外 / 可见光）
        for key, ch_idx in [("weight_ir", 0), ("weight_vi", 1)]:
            data = attn_dict_batch["modality_weight"][idx, ch_idx].cpu().numpy()
            plt.imshow(data, cmap="gray")
            plt.axis("off")
            plt.title(key)
            plt.savefig(paths[key])
            plt.close()

        # 4. 通道注意力柱状图
        for key, attn_key in [("channel_bar_ir", "channel_weight_ir"),
                              ("channel_bar_vi", "channel_weight_vi")]:
            data = attn_dict_batch[attn_key][idx, :, 0, 0].cpu().numpy()
            plt.figure(figsize=(8, 3))
            plt.bar(np.arange(len(data)), data, color='gray')
            plt.title(key)
            plt.savefig(paths[key])
            plt.close()

        # 5. 模态偏好图（红：红外，蓝：可见光）
        w_ir = attn_dict_batch["modality_weight"][idx, 0].cpu().numpy()
        w_vi = attn_dict_batch["modality_weight"][idx, 1].cpu().numpy()

        # 清洗非法值
        w_ir = np.nan_to_num(w_ir, nan=0.0, posinf=0.0, neginf=0.0)
        w_vi = np.nan_to_num(w_vi, nan=0.0, posinf=0.0, neginf=0.0)

        # 可视化图
        rgb = np.zeros((w_ir.shape[0], w_ir.shape[1], 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(w_ir * 255, 0, 255).astype(np.uint8)   # 红
        rgb[..., 2] = np.clip(w_vi * 255, 0, 255).astype(np.uint8)   # 蓝

        plt.imsave(paths["modality_bias_map"], rgb)


        # 6. ✅ 保存 flow 网格变形图
        flow = flow_batch[idx]  # Tensor: [2, H, W] or [1, 2, H, W]

        if flow.dim() == 4:
            flow = flow.squeeze(0)  # 有些网络可能输出 [1, 2, H, W]

        C, H, W = flow.shape
        # 像素单位 flow 用于网格图
        flow_expand = flow.clone()
        flow_expand[0] *= (W / 2)
        flow_expand[1] *= (H / 2)


        # 调用保存网格图
        visualize_grid(flow_expand, paths["flow_grid"])

    # print(f"✅ Epoch {epoch} 保存了 {B} 张图像的融合图和注意力图。")






