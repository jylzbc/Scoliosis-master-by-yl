import torch
import torch.nn as nn
from yl_attention import RectangularAttention2D
from yl_attention import SSM2DAttn
from yl_attention import SE2DAttn, ECA2DAttn, CoordAtt2D, DAT2DAttn, EA2DAttn, NAT2DBlock, SEA2DAttn, Skip2DAttn, LINEA2DAttn, Radial2DAttn
from yl_attention import CBAM2DAttn, CC2DAttn, Triplet2DAttn, PSA2DAttn, HAT2DAttn, SANet2DAttn, DSANet2DAttn, SegMAN2DAttn

def channel_shuffle(x, groups):
    batchsize, num_channels, height, width = x.data.size()
    channels_per_group = num_channels // groups

    # reshape
    x = x.view(batchsize, groups,
               channels_per_group, height, width)

    x = torch.transpose(x, 1, 2).contiguous()

    # flatten
    x = x.view(batchsize, -1, height, width)

    return x

def depthwise_conv(i, o, kernel_size, stride=1, padding=0, bias=False, dilation=1):
    return nn.Conv2d(i, o, kernel_size, stride, padding, bias=bias, groups=i, dilation=dilation)

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride):
        super(InvertedResidual, self).__init__()

        if not (1 <= stride <= 3):
            raise ValueError('illegal stride value')
        self.stride = stride

        branch_features = oup // 2
        assert (self.stride != 1) or (inp == branch_features << 1)

        if self.stride > 1:
            self.branch1 = nn.Sequential(
                depthwise_conv(inp, inp, kernel_size=3, stride=self.stride, padding=1),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
            )

        self.branch2 = nn.Sequential(
            nn.Conv2d(inp if (self.stride > 1) else branch_features,
                      branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(branch_features),
            nn.ReLU(inplace=True),
            depthwise_conv(branch_features, branch_features, kernel_size=5, stride=self.stride, padding=4, dilation=2),
            nn.BatchNorm2d(branch_features),
            nn.Conv2d(branch_features, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(branch_features),
            nn.ReLU(inplace=True),
        )


    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)

        out = channel_shuffle(out, 2)

        return out


class InvertedResidualUpsample(nn.Module):
    def __init__(self, inp, oup, stride):
        super(InvertedResidualUpsample, self).__init__()

        if not (1 <= stride <= 3):
            raise ValueError('illegal stride value')
        self.stride = stride

        branch_features = oup // 2
        assert (self.stride != 1) or (inp == branch_features << 1)

        if self.stride > 1:
            self.branch1 = nn.Sequential(
                self.depthwise_conv_upsample(inp, inp, kernel_size=4, stride=self.stride, padding=1),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
            )

            self.branch2 = nn.Sequential(
                nn.Conv2d(inp if (self.stride > 1) else branch_features,
                          branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
                self.depthwise_conv_upsample(branch_features, branch_features, kernel_size=4, stride=self.stride, padding=1),
                nn.BatchNorm2d(branch_features),
                nn.Conv2d(branch_features, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
            )
        else:  # stride == 1
            self.branch2 = nn.Sequential(
                nn.Conv2d(inp if (self.stride > 1) else branch_features,
                          branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
                # depthwise_conv(branch_features, branch_features, kernel_size=3, stride=self.stride, padding=1),
                depthwise_conv(branch_features, branch_features, kernel_size=5, stride=self.stride, padding=4, dilation=2),
                nn.BatchNorm2d(branch_features),
                nn.Conv2d(branch_features, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True),
            )

    @staticmethod
    def depthwise_conv_upsample(i, o, kernel_size, stride, padding, bias=False):
        return nn.ConvTranspose2d(i, o, kernel_size, stride, padding, bias=bias, groups=i)

    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)

        out = channel_shuffle(out, 2)

        return out


class LadderModelAdd(nn.Module):
    def __init__(self, in_channels=1, enc_attn: str = "ssm1", dec_attn: str = "skipp"):
        super(LadderModelAdd, self).__init__()
        out_channels = 7 + 1
        self._stage_out_channels = [64, 64, 128, 256, 1024]
        self._stage_in_channels_dec = [1024, 256, 128, 64, 64]
        self._stage_out_channels_dec = [256, 128, 64, 64, out_channels]

        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, self._stage_out_channels[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(self._stage_out_channels[0]),
            nn.ReLU(inplace=True),
        )

        input_channels = self._stage_out_channels[0]
        stage_names = ['encoder{}'.format(i) for i in [1, 2, 3, 4]]
        stages_repeats = [4, 4, 8, 4]
        for name, repeats, output_channels in zip(
                stage_names, stages_repeats, self._stage_out_channels[1:]):
            seq = [InvertedResidual(input_channels, output_channels, 2)]
            for i in range(repeats - 1):
                seq.append(InvertedResidual(output_channels, output_channels, 1))
            setattr(self, name, nn.Sequential(*seq))
            input_channels = output_channels

        stage_names = ['decoder{}'.format(i) for i in [4, 3, 2, 1]]
        stages_repeats = [4, 8, 4, 4]
        for name, repeats, input_channels, output_channels in zip(
                stage_names, stages_repeats, self._stage_in_channels_dec[:4], self._stage_out_channels_dec[:4]):
            seq = [InvertedResidualUpsample(input_channels, output_channels, 2)]
            for i in range(repeats - 1):
                seq.append(InvertedResidualUpsample(output_channels, output_channels, 1))
            setattr(self, name, nn.Sequential(*seq))

        enc = enc_attn.lower()
        if enc == "ssm":
            if isinstance(self.encoder2[1], InvertedResidual) and self.encoder2[1].stride == 1:
                self.encoder2[1] = SSM2DAttn(dim=self._stage_out_channels[2], expansion=2.0, drop=0.0)
            else:
                for i, m in enumerate(self.encoder2):
                    if isinstance(m, InvertedResidual) and m.stride == 1:
                        self.encoder2[i] = SSM2DAttn(dim=self._stage_out_channels[2], expansion=2.0, drop=0.0)
                        break
            if isinstance(self.encoder3[1], InvertedResidual) and self.encoder3[1].stride == 1:
                self.encoder3[1] = SSM2DAttn(dim=self._stage_out_channels[3], expansion=2.0, drop=0.0)
            else:
                for i, m in enumerate(self.encoder3):
                    if isinstance(m, InvertedResidual) and m.stride == 1:
                        self.encoder3[i] = SSM2DAttn(dim=self._stage_out_channels[3], expansion=2.0, drop=0.0)
                        break
        elif enc == "se":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = SE2DAttn(dim=self._stage_out_channels[2], reduction=16, init_gamma=0.0)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = SE2DAttn(dim=self._stage_out_channels[3], reduction=16, init_gamma=0.0)
        elif enc == "eca":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = ECA2DAttn(dim=self._stage_out_channels[2], adaptive=True, init_gamma=0.0)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = ECA2DAttn(dim=self._stage_out_channels[3], adaptive=True, init_gamma=0.0)
        elif enc == "coord":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = CoordAtt2D(dim=self._stage_out_channels[2], reduction=32, init_gamma=0.0)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = CoordAtt2D(dim=self._stage_out_channels[3], reduction=32, init_gamma=0.0)
        elif enc == "dat":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = DAT2DAttn(dim=self._stage_out_channels[2], heads=4, n_points=4, init_gamma=0.0)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = DAT2DAttn(dim=self._stage_out_channels[3], heads=4, n_points=4, init_gamma=0.0)
        elif enc == "ea":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = EA2DAttn(dim=self._stage_out_channels[2], S=64, init_gamma=0.0)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = EA2DAttn(dim=self._stage_out_channels[3], S=64, init_gamma=0.0)
        elif enc == "nat":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = NAT2DBlock(dim=self._stage_out_channels[2], num_heads=4, kernel_size=7, dilation=1, mlp_ratio=4.0, drop=0.0, drop_path=0.0)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = NAT2DBlock(dim=self._stage_out_channels[3], num_heads=8, kernel_size=7, dilation=1, mlp_ratio=4.0, drop=0.0, drop_path=0.0)
        elif enc == "sea":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = SEA2DAttn(dim=self._stage_out_channels[2], num_heads=4, group_size=64, topk_groups=4)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = SEA2DAttn(dim=self._stage_out_channels[3], num_heads=4, group_size=64, topk_groups=4)
        elif enc == "skip":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = Skip2DAttn(dim=self._stage_out_channels[2], reduction=4)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = Skip2DAttn(dim=self._stage_out_channels[3], reduction=4)
        elif enc == "linea":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = LINEA2DAttn(dim=self._stage_out_channels[2], num_heads=4, mlp_ratio=2.0, drop=0.0, attn_drop=0.0, drop_path=0.0)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = LINEA2DAttn(dim=self._stage_out_channels[3], num_heads=4, mlp_ratio=2.0, drop=0.0, attn_drop=0.0, drop_path=0.0)
        elif enc == "radial":
            if hasattr(self, "encoder2") and len(self.encoder2) > 1:
                self.encoder2[1] = Radial2DAttn(dim=self._stage_out_channels[2], num_heads=4, mlp_ratio=2.0)
            if hasattr(self, "encoder3") and len(self.encoder3) > 1:
                self.encoder3[1] = Radial2DAttn(dim=self._stage_out_channels[3], num_heads=4, mlp_ratio=2.0)
        else:
            pass

        dec = dec_attn.lower()
        if dec == "rect":
            self.da4 = RectangularAttention2D(self._stage_out_channels_dec[0], reduction=16, learn_temperature=True, init_tau=10.0)
            self.da3 = RectangularAttention2D(self._stage_out_channels_dec[1], reduction=16, learn_temperature=True, init_tau=10.0)
            self.da2 = RectangularAttention2D(self._stage_out_channels_dec[2], reduction=16, learn_temperature=True, init_tau=10.0)
            self.da1 = RectangularAttention2D(self._stage_out_channels_dec[3], reduction=16, learn_temperature=True, init_tau=10.0)
        elif dec == "cbam":
            self.da4 = CBAM2DAttn(self._stage_out_channels_dec[0], reduction=16, kernel_size=7)
            self.da3 = CBAM2DAttn(self._stage_out_channels_dec[1], reduction=16, kernel_size=7)
            self.da2 = CBAM2DAttn(self._stage_out_channels_dec[2], reduction=16, kernel_size=7)
            self.da1 = CBAM2DAttn(self._stage_out_channels_dec[3], reduction=16, kernel_size=7)
        elif dec == "cc":
            self.da4 = CC2DAttn(self._stage_out_channels_dec[0], reduction=4, init_gamma=0.0)
            self.da3 = CC2DAttn(self._stage_out_channels_dec[1], reduction=4, init_gamma=0.0)
            self.da2 = CC2DAttn(self._stage_out_channels_dec[2], reduction=4, init_gamma=0.0)
            self.da1 = CC2DAttn(self._stage_out_channels_dec[3], reduction=4, init_gamma=0.0)
        elif dec == "triplet":
            self.da4 = Triplet2DAttn(self._stage_out_channels_dec[0], kernel_size=7)
            self.da3 = Triplet2DAttn(self._stage_out_channels_dec[1], kernel_size=7)
            self.da2 = Triplet2DAttn(self._stage_out_channels_dec[2], kernel_size=7)
            self.da1 = Triplet2DAttn(self._stage_out_channels_dec[3], kernel_size=7)
        elif dec == "psa":
            self.da4 = PSA2DAttn(self._stage_out_channels_dec[0], reduction=8)
            self.da3 = PSA2DAttn(self._stage_out_channels_dec[1], reduction=8)
            self.da2 = PSA2DAttn(self._stage_out_channels_dec[2], reduction=8)
            self.da1 = PSA2DAttn(self._stage_out_channels_dec[3], reduction=8)
        elif dec == "hat":
            self.da4 = HAT2DAttn(self._stage_out_channels_dec[0], num_heads=4, window_size=8, reduction=4, init_gamma=0.0)
            self.da3 = HAT2DAttn(self._stage_out_channels_dec[1], num_heads=4, window_size=8, reduction=4, init_gamma=0.0)
            self.da2 = HAT2DAttn(self._stage_out_channels_dec[2], num_heads=4, window_size=8, reduction=4, init_gamma=0.0)
            self.da1 = HAT2DAttn(self._stage_out_channels_dec[3], num_heads=4, window_size=8, reduction=4, init_gamma=0.0)
        elif dec == "sanet":
            self.da4 = SANet2DAttn(self._stage_out_channels_dec[0], reduction=16, kernel_size=7)
            self.da3 = SANet2DAttn(self._stage_out_channels_dec[1], reduction=16, kernel_size=7)
            self.da2 = SANet2DAttn(self._stage_out_channels_dec[2], reduction=16, kernel_size=7)
            self.da1 = SANet2DAttn(self._stage_out_channels_dec[3], reduction=16, kernel_size=7)
        elif dec == "dsanet":
            self.da4 = DSANet2DAttn(self._stage_out_channels_dec[0], reduction=16, kernel_size=7)
            self.da3 = DSANet2DAttn(self._stage_out_channels_dec[1], reduction=16, kernel_size=7)
            self.da2 = DSANet2DAttn(self._stage_out_channels_dec[2], reduction=16, kernel_size=7)
            self.da1 = DSANet2DAttn(self._stage_out_channels_dec[3], reduction=16, kernel_size=7)
        elif dec == "skip":
            self.da4 = Skip2DAttn(self._stage_out_channels_dec[0], reduction=4)
            self.da3 = Skip2DAttn(self._stage_out_channels_dec[1], reduction=4)
            self.da2 = Skip2DAttn(self._stage_out_channels_dec[2], reduction=4)
            self.da1 = Skip2DAttn(self._stage_out_channels_dec[3], reduction=4)
        elif dec == "radial":
            self.da4 = Radial2DAttn(self._stage_out_channels_dec[0], num_heads=4, mlp_ratio=2.0)
            self.da3 = Radial2DAttn(self._stage_out_channels_dec[1], num_heads=4, mlp_ratio=2.0)
            self.da2 = Radial2DAttn(self._stage_out_channels_dec[2], num_heads=4, mlp_ratio=2.0)
            self.da1 = Radial2DAttn(self._stage_out_channels_dec[3], num_heads=4, mlp_ratio=2.0)
        elif dec == "segman":
            self.da4 = SegMAN2DAttn(self._stage_out_channels_dec[0], num_heads=4, kernel_size=7, mlp_ratio=2.0)
            self.da3 = SegMAN2DAttn(self._stage_out_channels_dec[1], num_heads=4, kernel_size=7, mlp_ratio=2.0)
            self.da2 = SegMAN2DAttn(self._stage_out_channels_dec[2], num_heads=4, kernel_size=7, mlp_ratio=2.0)
            self.da1 = SegMAN2DAttn(self._stage_out_channels_dec[3], num_heads=4, kernel_size=7, mlp_ratio=2.0)

        else:
            self.da4 = nn.Identity()
            self.da3 = nn.Identity()
            self.da2 = nn.Identity()
            self.da1 = nn.Identity()

        input_channels = self._stage_in_channels_dec[-1]
        output_channels = self._stage_out_channels_dec[-1]
        self.final = nn.Sequential(
            nn.Conv2d(input_channels, input_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(input_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_channels, output_channels, 1, 1, 0)
        )

    def forward(self, x):
        init = self.initial(x)
        e1 = self.encoder1(init)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        d4 = self.decoder4(e4)
        d4 = self.da4(d4)
        d4_cat = torch.add(d4, e3)

        d3 = self.decoder3(d4_cat)
        d3 = self.da3(d3)
        d3_cat = torch.add(d3, e2)

        d2 = self.decoder2(d3_cat)
        d2 = self.da2(d2)
        d2_cat = torch.add(d2, e1)

        d1 = self.decoder1(d2_cat)
        d1 = self.da1(d1)

        final = self.final(d1)
        res_dict = {"pcm": final[:, 0:7], "paf": final[:, 7:8]}
        return res_dict


if __name__=="__main__":
    import numpy as np
    ladder = LadderModelAdd().cuda()
    print(ladder)
    input = np.zeros([2, 1, 256, 256], np.float32)
    t_input = torch.from_numpy(input).cuda()
    out = ladder(t_input)
