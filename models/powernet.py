"""POWER-Net: Physics-Oriented Weighted Residual Refinement for Lightweight
Underwater Image Enhancement (ICIP 2026 Workshop).

Physics front-end (ChromaDepth, BackgroundLight, PhysicsCore) inverts a
wavelength-aware image-formation model; a lightweight residual refiner
corrects the physics estimate. 207,031 parameters.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
#  SECTION 1 - ZERO-PARAM SIGNAL PROCESSING
# =============================================================================

def box_filter(x, r):
    k = 2 * r + 1
    x = F.pad(x, [r, r, r, r], mode='replicate')
    return F.avg_pool2d(x, kernel_size=k, stride=1, padding=0)


class ChromaDepth(nn.Module):
    """Zero-param depth proxy. Unchanged from previous models."""
    def __init__(self, r=8, eps=1e-2):
        super().__init__()
        self.r, self.eps = r, eps

    def _guided(self, p, g):
        r    = self.r
        mI   = box_filter(g, r);  mp  = box_filter(p, r)
        mIp  = box_filter(g * p, r);  mII = box_filter(g * g, r)
        var  = mII - mI * mI;  cov = mIp - mI * mp
        a    = cov / (var + self.eps);  b = mp - a * mI
        return box_filter(a, r) * g + box_filter(b, r)

    def forward(self, I):
        raw  = I.max(1, keepdim=True).values - I.min(1, keepdim=True).values
        lum  = I.mean(1, keepdim=True)
        tau  = self._guided(raw, lum)
        B    = tau.shape[0]
        flat = tau.reshape(B, -1)
        lo   = flat.min(1).values.reshape(B, 1, 1, 1)
        hi   = flat.max(1).values.reshape(B, 1, 1, 1) + 1e-8
        return (tau - lo) / (hi - lo)


# =============================================================================
#  SECTION 2 - BACKGROUND LIGHT  (83 params)
# =============================================================================

class BackgroundLight(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(6, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, 3), nn.Sigmoid())
        nn.init.xavier_uniform_(self.mlp[0].weight, gain=0.5)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.xavier_uniform_(self.mlp[2].weight, gain=0.5)
        nn.init.zeros_(self.mlp[2].bias)

    def _coarse(self, I):
        B = I.shape[0]
        lum = I.mean(1).reshape(B, -1)
        k   = max(1, int(0.005 * lum.shape[1]))
        idx = lum.topk(k, dim=1).indices
        Ifl = I.reshape(B, 3, -1)
        return Ifl.gather(2, idx.unsqueeze(1).expand(-1, 3, -1)).mean(2)

    def forward(self, I):
        feat = torch.cat([self._coarse(I), I.mean(dim=[2, 3])], dim=1)
        return self.mlp(feat).unsqueeze(-1).unsqueeze(-1)


# =============================================================================
#  SECTION 3 - PHYSICS CORE  (3 scalars, t_min=0.10)
# =============================================================================

class PhysicsCore(nn.Module):
    def __init__(self, t_min=0.10):
        super().__init__()
        self.t_min = t_min
        self.log_beta_B  = nn.Parameter(torch.zeros(1))
        self.log_alpha_R = nn.Parameter(torch.tensor(1.1))
        self.log_alpha_G = nn.Parameter(torch.tensor(0.4))

    def forward(self, I, tau, B_inf):
        beta_B  = torch.exp(self.log_beta_B)
        alpha_R = torch.exp(self.log_alpha_R).clamp(1.01, 10.0)
        alpha_G = torch.exp(self.log_alpha_G).clamp(1.01, alpha_R.detach())
        t_B = (self.t_min + (1-self.t_min)*torch.exp(-beta_B*tau)).clamp(self.t_min, 0.999)
        T   = torch.cat([t_B.pow(alpha_R).clamp(self.t_min, 0.999),
                         t_B.pow(alpha_G).clamp(self.t_min, 0.999),
                         t_B], dim=1)
        J   = ((I - B_inf*(1-T)) / T).clamp(0.0, 1.0)
        return J, T


# =============================================================================
#  SECTION 4 - LAYERNORM 2D
# =============================================================================

class LayerNorm2d(nn.Module):
    def __init__(self, ch, eps=1e-6):
        super().__init__()
        self.w, self.b = nn.Parameter(torch.ones(ch)), nn.Parameter(torch.zeros(ch))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x-u).pow(2).mean(1, keepdim=True)
        x = (x-u) / (s+self.eps).sqrt()
        return self.w.view(1,-1,1,1)*x + self.b.view(1,-1,1,1)


class EffBlockV2(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm1 = LayerNorm2d(ch)
        self.dw    = nn.Conv2d(ch, ch, 3, 1, 1, groups=ch, bias=True)
        self.pw1   = nn.Conv2d(ch, 2*ch, 1, bias=True)
        self.sca   = nn.Conv2d(ch, ch, 1, bias=True)    # SCA: global channel context
        self.pw2   = nn.Conv2d(ch, ch, 1, bias=True)
        self.beta  = nn.Parameter(torch.zeros(1, ch, 1, 1))
        self.norm2 = LayerNorm2d(ch)
        self.ffn1  = nn.Conv2d(ch, 2*ch, 1, bias=True)
        self.ffn2  = nn.Conv2d(ch, ch, 1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x):
        h = self.norm1(x)
        h = self.pw1(self.dw(h))
        a, b = h.chunk(2, dim=1)
        h = a * b * self.sca(F.adaptive_avg_pool2d(a*b, 1))
        x = x + self.beta * self.pw2(h)
        h = self.norm2(x)
        a, b = self.ffn1(h).chunk(2, dim=1)
        return x + self.gamma * self.ffn2(a * b)



class MDTABlock(nn.Module):
    def __init__(self, ch, heads=4, expand=1.5):
        super().__init__()
        assert ch % heads == 0, f'ch={ch} must be divisible by heads={heads}'
        self.heads = heads

        # -- Attention ------------------------------------------------------
        self.norm1   = LayerNorm2d(ch)
        # QKV: 1-1 conv then depth-wise 3-3 (dual-scale feature)
        self.qkv     = nn.Conv2d(ch, 3*ch, 1, bias=False)
        self.qkv_dw  = nn.Conv2d(3*ch, 3*ch, 3, 1, 1,
                                  groups=3*ch, bias=False)
        self.proj    = nn.Conv2d(ch, ch, 1, bias=False)
        # Learnable temperature per head (controls attention sharpness)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.beta    = nn.Parameter(torch.zeros(1, ch, 1, 1))

        # -- Gated FFN ------------------------------------------------------
        # Gating: ffn_in ? DWConv ? split ? gate ? ffn_out
        # (like GDFN in Restormer but simpler)
        mid = int(ch * expand * 2)    # expand - 2 because of gating split
        self.norm2   = LayerNorm2d(ch)
        self.ffn_in  = nn.Conv2d(ch,      mid,   1, bias=False)
        self.ffn_dw  = nn.Conv2d(mid,     mid,   3, 1, 1,
                                  groups=mid, bias=False)
        self.ffn_out = nn.Conv2d(mid//2,  ch,    1, bias=False)
        self.gamma   = nn.Parameter(torch.zeros(1, ch, 1, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.heads
        d = C // h                          # dim per head

        # -- Attention path -------------------------------------------------
        y   = self.norm1(x)
        qkv = self.qkv_dw(self.qkv(y))    # [B, 3C, H, W]
        q, k, v = qkv.chunk(3, dim=1)      # each [B, C, H, W]

        # Reshape: [B, heads, d, H*W]
        q = q.reshape(B, h, d, H*W)
        k = k.reshape(B, h, d, H*W)
        v = v.reshape(B, h, d, H*W)

        # Normalize across spatial dim (makes attention scale-invariant)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Transposed attention: [B,h,d,HW] - [B,h,HW,d] ? [B,h,d,d]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.temperature
        attn = F.softmax(attn, dim=-1)     # [B, heads, d, d]

        # Apply: [B,h,d,d] - [B,h,d,HW] ? [B,h,d,HW]
        out  = torch.matmul(attn, v)
        out  = out.reshape(B, C, H, W)
        out  = self.proj(out)
        x    = x + self.beta * out

        # -- Gated FFN path -------------------------------------------------
        y = self.ffn_dw(self.ffn_in(self.norm2(x)))  # [B, mid, H, W]
        y1, y2 = y.chunk(2, dim=1)                    # each [B, mid//2, H, W]
        y = F.gelu(y1) * y2                            # gating
        x = x + self.gamma * self.ffn_out(y)
        return x


class ResidualRefiner(nn.Module):

    def __init__(self,
                 chs   = (16, 32, 48),
                 enc   = (2, 4),
                 bot   = 6,
                 dec   = (2, 2),
                 heads = 4,
                 expand = 1.5):
        super().__init__()
        c1, c2, c3 = chs
        e1, e2     = enc
        d1, d2     = dec

        # Separate modality stems (3 - Conv(3?4) + Conv(12?c1))
        self.stem_I = nn.Conv2d(3, 4, 1, bias=True)
        self.stem_J = nn.Conv2d(3, 4, 1, bias=True)
        self.stem_T = nn.Conv2d(3, 4, 1, bias=True)
        self.stem   = nn.Conv2d(12, c1, 3, 1, 1, bias=True)

        # Encoder
        self.enc1  = nn.Sequential(*[EffBlockV2(c1) for _ in range(e1)])
        self.down1 = nn.Conv2d(c1, c2, 2, 2, bias=True)   # stride-2, preserves info better than pool
        self.enc2  = nn.Sequential(*[EffBlockV2(c2) for _ in range(e2)])
        self.down2 = nn.Conv2d(c2, c3, 2, 2, bias=True)

        # Bottleneck - MDTA blocks (the key change)
        self.bottleneck = nn.Sequential(
            *[MDTABlock(c3, heads=heads, expand=expand) for _ in range(bot)])

        # Decoder
        self.up2   = nn.Conv2d(c3, c2, 1, bias=True)
        self.fuse2 = nn.Conv2d(c2+c2, c2, 1, bias=True)
        self.dec2  = nn.Sequential(*[EffBlockV2(c2) for _ in range(d2)])

        # Auxiliary output (1/2 scale, training only)
        self.aux_out = nn.Conv2d(c2, 3, 3, 1, 1, bias=True)
        nn.init.zeros_(self.aux_out.weight)
        nn.init.zeros_(self.aux_out.bias)

        self.up1   = nn.Conv2d(c2, c1, 1, bias=True)
        self.fuse1 = nn.Conv2d(c1+c1, c1, 1, bias=True)
        self.dec1  = nn.Sequential(*[EffBlockV2(c1) for _ in range(d1)])

        self.out   = nn.Conv2d(c1, 3, 3, 1, 1, bias=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        # Per-channel gate (R,G,B each independently gated)
        self.alpha = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, I, J_phys, T, return_aux=False):
        # Modality-specific feature extraction
        x  = F.gelu(self.stem(
            torch.cat([self.stem_I(I), self.stem_J(J_phys), self.stem_T(T)], 1)))

        # Encode
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))

        # Bottleneck: MDTA gives global channel attention
        bt = self.bottleneck(self.down2(e2))

        # Decode
        d2 = F.interpolate(bt, scale_factor=2, mode='bilinear', align_corners=False)
        d2 = self.fuse2(torch.cat([self.up2(d2), e2], 1))
        d2 = self.dec2(d2)
        aux = self.aux_out(d2)    # [B,3,H/2,W/2] - auxiliary supervision

        d1 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)
        d1 = self.fuse1(torch.cat([self.up1(d1), e1], 1))
        d1 = self.dec1(d1)
        r  = self.out(d1)         # [B,3,H,W] - residual

        return (r, aux) if return_aux else r


# =============================================================================
#  SECTION 8 - POWER-Net (full model)
# =============================================================================

class POWERNet(nn.Module):

    def __init__(self,
                 t_min  = 0.10,
                 depth_r = 8,
                 chs    = (16, 32, 48),
                 enc    = (2, 4),
                 bot    = 6,
                 dec    = (2, 2),
                 heads  = 4,
                 expand = 1.5):
        super().__init__()
        self.cdepth  = ChromaDepth(r=depth_r)
        self.bglight = BackgroundLight(hidden=8)
        self.physics = PhysicsCore(t_min=t_min)
        self.refiner = ResidualRefiner(
            chs=chs, enc=enc, bot=bot, dec=dec,
            heads=heads, expand=expand)

    @staticmethod
    def _pad(x):
        _, _, H, W = x.shape
        ph, pw = (4-H%4)%4, (4-W%4)%4
        if ph or pw:
            x = F.pad(x, [0, pw, 0, ph], mode='reflect')
        return x, ph, pw

    @staticmethod
    def _unpad(x, ph, pw):
        H, W = x.shape[-2:]
        return x[..., :H-ph if ph else H, :W-pw if pw else W]

    def forward(self, I, return_aux=False):
        I = I.clamp(0.0, 1.0)
        I, ph, pw = self._pad(I)

        tau       = self.cdepth(I)
        B_inf     = self.bglight(I)
        J_phys, T = self.physics(I, tau, B_inf)

        if self.training:
            r, aux_r = self.refiner(I, J_phys, T, return_aux=True)
        else:
            r    = self.refiner(I, J_phys, T, return_aux=False)
            aux_r = None

        gate  = torch.sigmoid(self.refiner.alpha)
        J_out = (J_phys + gate * r).clamp(0.0, 1.0)
        J_out = self._unpad(J_out, ph, pw)

        if not return_aux:
            return J_out

        return J_out, {
            'J_phys': self._unpad(J_phys, ph, pw),
            'tau'   : self._unpad(tau,    ph, pw),
            'T'     : self._unpad(T,      ph, pw),
            'aux_r' : aux_r,
            'B_inf' : B_inf.squeeze(-1).squeeze(-1),
            'beta_B': torch.exp(self.physics.log_beta_B).item(),
            'alpha_R': torch.exp(self.physics.log_alpha_R).item(),
            'alpha_G': torch.exp(self.physics.log_alpha_G).item(),
        }



# Backward-compatible alias (name used during development)
AquaFormer = POWERNet
