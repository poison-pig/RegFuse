import torch
import torch.nn as nn
import torch.nn.functional as F


def print_mem(tag):
    allocated = torch.cuda.memory_allocated() / 1024**2  # MB
    reserved = torch.cuda.memory_reserved() / 1024**2
    print(f"[{tag}] Allocated: {allocated:.2f} MB, Reserved: {reserved:.2f} MB")


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, d=1, groups=1, act=True, bn=True):
        super().__init__()
        if p is None:
            p = (k // 2) * d
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, groups=groups, bias=not bn)
        self.act = nn.LeakyReLU(0.1, inplace=True) if act else nn.Identity()
    def forward(self, x):
        return self.act(self.conv(x))




class SepConv(nn.Module):

    def __init__(self, in_ch, out_ch, k=3, d=1):
        super().__init__()
        p = (k//2)*d
        self.dw = ConvBNAct(in_ch, in_ch, k=k, d=d, p=p, groups=in_ch)
        self.pw = ConvBNAct(in_ch, out_ch, k=1, p=0)
    def forward(self, x): return self.pw(self.dw(x))


class DenseStem(nn.Module):
    def __init__(self, in_ch=1, base=32):
        super().__init__()

        self.c1 = ConvBNAct(in_ch, base//2, k=1)
        self.c2 = ConvBNAct(in_ch + base//2, base//2, k=3)
        self.c3 = ConvBNAct(in_ch + base, base, k=3)  # 累计 in_ch + base
        self.out_proj = ConvBNAct(in_ch + base + base//2, base, k=1)  # 汇聚为 base=32
    def forward(self, x):
        x1 = self.c1(x)                          # (B, base/2, H, W)
        x2 = self.c2(torch.cat([x, x1], 1))      # (B, base/2, H, W)
        x3 = self.c3(torch.cat([x, x1, x2], 1))  # (B, base,   H, W)

        out = self.out_proj(torch.cat([x, x1, x3], 1))  # (B, base, H, W)
        return out                      # 统一输出 32 通道


class MultiScaleBranch(nn.Module):
    def __init__(self, in_ch=32, out_ch=32):
        super().__init__()
        self.p1 = SepConv(in_ch, out_ch//4, k=3, d=1)
        self.p2 = SepConv(in_ch, out_ch//4, k=3, d=2)
        self.p3 = SepConv(in_ch, out_ch//4, k=3, d=4)
        self.p4_pool = nn.AvgPool2d(3, stride=1, padding=1)
        self.p4 = ConvBNAct(in_ch, out_ch//4, k=1)  # 池化后压缩
        self.mix = ConvBNAct(out_ch, out_ch, k=3)   # 融合一下
    def forward(self, x):
        a = self.p1(x)
        b = self.p2(x)
        c = self.p3(x)
        d = self.p4(self.p4_pool(x))
        return self.mix(torch.cat([a, b, c, d], 1))     # (B, out_ch, H, W)


class TextureBranch(nn.Module):
    def __init__(self, in_ch=32, out_ch=32):
        super().__init__()

        self.pre = ConvBNAct(in_ch, 8, k=1)

        k_sobel_x = torch.tensor([[[-1,0,1],[-2,0,2],[-1,0,1]]], dtype=torch.float32)
        k_sobel_y = torch.tensor([[[-1,-2,-1],[0,0,0],[1,2,1]]], dtype=torch.float32)
        k_lap     = torch.tensor([[[0,1,0],[1,-4,1],[0,1,0]]], dtype=torch.float32)
        k_sharp   = torch.tensor([[[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]], dtype=torch.float32)  # high-boost

        self.register_buffer("k_sx", k_sobel_x)
        self.register_buffer("k_sy", k_sobel_y)
        self.register_buffer("k_lp", k_lap)
        self.register_buffer("k_hb", k_sharp)

        self.dw_sx = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)
        self.dw_sy = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)
        self.dw_lp = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)
        self.dw_hb = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)

        for m, k in zip([self.dw_sx, self.dw_sy, self.dw_lp, self.dw_hb],
                        [self.k_sx,   self.k_sy,   self.k_lp,   self.k_hb]):
            w = torch.zeros_like(m.weight.data)

            for c in range(w.shape[0]):
                w[c, 0, :, :] = k[0]
            m.weight = nn.Parameter(w, requires_grad=False)


        self.fuse = nn.Sequential(
            ConvBNAct(8*4, 32, k=1),
            SepConv(32, out_ch, k=3, d=1)
        )

    def forward(self, x):
        x = self.pre(x)  # (B,8,H,W)
        sx = self.dw_sx(x)
        sy = self.dw_sy(x)
        lp = self.dw_lp(x)
        hb = self.dw_hb(x)
        feat = torch.cat([sx, sy, lp, hb], 1)  # (B,32,H,W)
        return self.fuse(feat)                 # (B,out_ch,H,W)




class SharedHead(nn.Module):
    def __init__(self, in_ch, out_ch=32):
        super().__init__()
        self.lowpass = SepConv(in_ch, in_ch, k=3, d=1)
        self.body = nn.Sequential(
            SepConv(in_ch, out_ch, k=3, d=2),
            SepConv(out_ch, out_ch, k=3, d=4),
            ConvBNAct(out_ch, out_ch, k=1)
        )
    def forward(self, x):
        x = self.lowpass(x) + x
        return self.body(x)  # (B,out_ch,H,W)

class UniqueHead(nn.Module):
    def __init__(self, in_ch, cond_ch=32, out_ch=32):
        super().__init__()
        self.cond = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(cond_ch, in_ch, 1), nn.Sigmoid()
        )
        self.body = nn.Sequential(
            ConvBNAct(in_ch, in_ch, k=3),
            SepConv(in_ch, out_ch, k=3, d=1),
            ConvBNAct(out_ch, out_ch, k=3),
        )
    def forward(self, fused, shared, cond_feat):
        x = fused - shared
        w = self.cond(cond_feat)
        x = x * (1.0 + 0.5*w)
        return self.body(x)





class Reconstructor(nn.Module):
    def __init__(self, in_ch=64, out_ch=1, base_ch=64):

        super().__init__()
        self.enc1 = ConvBNAct(in_ch*2, base_ch, k=3)
        self.enc2 = ConvBNAct(base_ch, base_ch//2, k=3)
        self.enc3 = ConvBNAct(base_ch//2, base_ch//4, k=3)

        self.out = nn.Conv2d(base_ch//4, out_ch, 3, 1, 1)

    def forward(self, feat):
        e1 = self.enc1(feat)    # (B,64,H,W)
        e2 = self.enc2(e1)      #
        e3 = self.enc3(e2)      #

        out = torch.sigmoid(self.out(e3))
        return out




class FlowPredictor(nn.Module):
    def __init__(self, in_ch=32, base_ch=32):
        super().__init__()

        self.enc1 = ConvBNAct(in_ch * 3, base_ch )
        self.enc2 = ConvBNAct(base_ch, base_ch*2, s=2)     # (B,64,H/2,W/2)
        self.enc3 = ConvBNAct(base_ch*2, base_ch*4, s=2)   # (B,128,H/4,W/4)
        self.enc4 = ConvBNAct(base_ch*4, base_ch*8, s=2)   # (B,256,H/8,W/8)

        self.cost_conv = nn.Sequential(
            ConvBNAct(base_ch*8, base_ch*4, k=3),
            ConvBNAct(base_ch*4, base_ch*2, k=3)
        )


        self.dec3 = ConvBNAct(base_ch*2 + base_ch*4, base_ch*4)

        self.att3 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(base_ch*4, base_ch*4//4, 1), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch*4//4, base_ch*4, 1), nn.Sigmoid()
        )

        self.dec2 = ConvBNAct(base_ch*4 + base_ch*2, base_ch*2)
        self.att2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(base_ch*2, base_ch*2//4, 1), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch*2//4, base_ch*2, 1), nn.Sigmoid()
        )

        self.dec1 = ConvBNAct(base_ch*2 + base_ch, base_ch)
        self.att1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(base_ch, base_ch//4, 1), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch//4, base_ch, 1), nn.Sigmoid()
        )

        # ---------- Output ----------
        self.out_conv = nn.Sequential(
            ConvBNAct(base_ch, base_ch//2, k=3),

            nn.Conv2d(base_ch//2, 2, 3, 1, 1)  # flow
        )

    def forward(self, S_vi, S_ir):
        """
        输入：共享特征 (B,C,H,W)
        输出：flow (B,2,H,W)
        """
        diff = S_ir - S_vi
        x = torch.cat([S_ir, S_vi, diff], 1)   # (B, 3C, H, W)

        # ---------- Encoder ----------
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        # ---------- Cost Volume ----------
        cost = self.cost_conv(e4)

        # ---------- Decoder ----------
        d3 = F.interpolate(cost, scale_factor=2, mode="bilinear", align_corners=True)
        d3 = self.dec3(torch.cat([d3, e3], 1))
        d3 = d3 * self.att3(d3)

        d2 = F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=True)
        d2 = self.dec2(torch.cat([d2, e2], 1))
        d2 = d2 * self.att2(d2)

        d1 = F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=True)
        d1 = self.dec1(torch.cat([d1, e1], 1))
        d1 = d1 * self.att1(d1)

        # ---------- Flow Output ----------
        flow = self.out_conv(d1)   # (B,2,H,W)
        return flow







class RegFuse(nn.Module):
    def __init__(self, stem_ch=32, head_ch=32):
        super().__init__()
        self.stem = DenseStem(in_ch=1, base=stem_ch)
        self.branch_ms   = MultiScaleBranch(in_ch=stem_ch, out_ch=stem_ch)
        self.branch_tex  = TextureBranch(in_ch=stem_ch, out_ch=stem_ch)

        self.merge = ConvBNAct(stem_ch * 2, stem_ch , k=3)
        self.shared_head = SharedHead(in_ch=stem_ch, out_ch=head_ch )
        self.unique_head = UniqueHead(in_ch=stem_ch, cond_ch=stem_ch, out_ch=head_ch )

        self.Reconstructor = Reconstructor(in_ch=stem_ch , out_ch=1, base_ch=stem_ch )
        self.FlowPredictor = FlowPredictor(in_ch=stem_ch, base_ch=stem_ch)

    def forward(self, ir, vi, warp):

        stem_ir = self.stem(ir)  # (B,32,H,W)
        f_ms_ir = self.branch_ms(stem_ir)  # (B,32,H,W)
        f_tex_ir = self.branch_tex(stem_ir)  # (B,32,H,W)
        fused_ir = self.merge(torch.cat([f_ms_ir, f_tex_ir], 1))  # (B,64,H,W)
        S_ir = self.shared_head(fused_ir)  # (B,32,H,W)
        U_ir = self.unique_head(fused_ir, S_ir, cond_feat=f_ms_ir)  # (B,32,H,W)

        stem_warp = self.stem(warp)  # (B,32,H,W)
        f_ms_warp = self.branch_ms(stem_warp)  # (B,32,H,W)
        f_tex_warp = self.branch_tex(stem_warp)  # (B,32,H,W)
        fused_warp = self.merge(torch.cat([f_ms_warp, f_tex_warp], 1))  # (B,64,H,W)
        S_warp = self.shared_head(fused_warp)  # (B,32,H,W)
        U_warp = self.unique_head(fused_warp, S_warp, cond_feat=f_tex_warp)  # (B,32,H,W)

        re_ir = self.Reconstructor(torch.cat([S_ir, U_ir], dim=1))
        re_Sir = self.Reconstructor(torch.cat([S_ir, torch.zeros_like(U_ir)], dim=1))
        re_Uir = self.Reconstructor(torch.cat([torch.zeros_like(S_ir), U_ir], dim=1))

        re_warp = self.Reconstructor(torch.cat([S_warp, U_warp], dim=1))
        re_Swarp = self.Reconstructor(torch.cat([S_warp, torch.zeros_like(U_warp)], dim=1))
        re_Uwarp = self.Reconstructor(torch.cat([torch.zeros_like(S_warp), U_warp], dim=1))

        flow = self.FlowPredictor( U_ir,  U_warp )


        return S_ir, S_warp, U_ir, U_warp, re_ir, re_warp, flow, re_Sir, re_Swarp, re_Uir, re_Uwarp






# ----------------------------
# 简单自检
# ----------------------------
if __name__ == "__main__":
    net = RegFuse(stem_ch=32, head_ch=32).to("cuda")
    ir = torch.randn(2,1,640,480).to("cuda")
    vi = torch.randn(2,1,640,480).to("cuda")
    S_ir, S_vi, U_ir, U_vi, re_ir, re_ir, flow, re_ir, re_ir, re_ir, re_ir = net(ir, vi, vi)
    print(S_ir.shape, U_ir.shape, U_vi.shape)  # 期待: torch.Size([2,32,640,480]) x3










