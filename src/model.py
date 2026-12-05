import torch
import torch.nn.functional as F
from torch import nn

from .loss import *


class _GradReverse(torch.autograd.Function):
    """Identity forward, negated (scaled) gradient backward."""

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x, lambd=1.0):
    return _GradReverse.apply(x, lambd)


class Encoder(nn.Module):
    def __init__(self, dim_list, dropout_rate=0.1):
        super().__init__()
        layers = []
        ## dim_list[0]: ori_gene_dim;dim_list[-1]:latent_dim
        for i in range(len(dim_list) - 2):
            layers.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], dim_list[i + 1]),
                    nn.BatchNorm1d(dim_list[i + 1]),
                    nn.LeakyReLU(),
                    nn.Dropout(dropout_rate),
                )
            )
        self.layer = nn.Sequential(*layers)

        self.mu = nn.Linear(dim_list[-2], dim_list[-1])
        self.log_var = nn.Linear(dim_list[-2], dim_list[-1])

    def forward(self, x):
        h = self.layer(x)
        mu = self.mu(h)
        log_var = self.log_var(h)
        z = self.reparameterize(mu, log_var)
        kl_loss = kl(mu, log_var)

        return z, kl_loss

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z


class Decoder(nn.Module):
    def __init__(self, dim_list, dropout_rate=0.1):
        super().__init__()
        layers = []
        ## dim_list[0]: ori_gene_dim;dim_list[-1]:latent_dim
        dim_list = dim_list[::-1]  # reverse a copy: in-place would mutate all_dim_list
        for i in range(len(dim_list) - 2):
            layers.append(
                nn.Sequential(
                    nn.Linear(dim_list[i], dim_list[i + 1]),
                    nn.BatchNorm1d(dim_list[i + 1]),
                    nn.LeakyReLU(),
                    nn.Dropout(dropout_rate),
                )
            )
        self.layer = nn.Sequential(*layers)

        self.layer.append(nn.Linear(dim_list[-2], dim_list[-1]))

    def forward(self, z):
        x = self.layer(z)
        return x


class Detective(nn.Module):
    def __init__(self, detect_dim_list, dropout_rate=0.1):
        super().__init__()
        layers = []
        ## dis_dim_list:[shared/specific_dim,...,shared/specific_dim]
        for i in range(len(detect_dim_list) - 1):
            layers.append(nn.Linear(detect_dim_list[i], detect_dim_list[i + 1]))
            if i < len(detect_dim_list) - 2:
                layers.append(nn.BatchNorm1d(detect_dim_list[i + 1]))
                layers.append(nn.LeakyReLU())
                layers.append(nn.Dropout(dropout_rate))
        self.layers = nn.Sequential(*layers)

    def forward(self, z_shared, z_specific, lambd=1.0):
        z_pred = self.layers(grad_reverse(z_shared, lambd))
        return mse(z_pred, z_specific)


class Sieve(nn.Module):
    def __init__(
        self,
        all_dim_list,
        dropout_rate=0.1,
        lambda_adv=1.0,
        n_batches=0,
        n_times=0,
        phate_omic=0,
        detach_detec_target=True,
        use_ot=True,
        ot_blur=0.05,
    ):
        super().__init__()
        ## all_dim_list:[omic1_dim_list[],omic2_dim_list[],omic3_dim_list[]......]
        ## en/decoder
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.omic_num = len(all_dim_list)
        self.n_batches = n_batches
        self.n_times = n_times
        self.phate_omic = phate_omic
        self.use_ot = use_ot
        self.ot_blur = ot_blur
        self.detach_detec_target = detach_detec_target
        for i in range(self.omic_num):
            lat = all_dim_list[i]  # [F_i + C, h, d]
            self.encoder.append(Encoder(lat, dropout_rate))
            # decoder input = latent + batch one-hot; decoder output = features only
            self.decoder.append(
                Decoder(
                    [lat[0] - n_batches, *lat[1:-1], lat[-1] + n_batches], dropout_rate
                )
            )
        self.all_dim = all_dim_list[0][-1]
        self.z_dim = self.all_dim // 2
        ## detactive
        detect_dim_list = [self.z_dim, 2 * self.z_dim, 2 * self.z_dim, self.z_dim]
        self.detec_1 = Detective(detect_dim_list)
        self.detec_2 = Detective(detect_dim_list)
        self.lambda_adv = lambda_adv

    def forward(self, x, t, p=None):
        # x: list[Tensor], i-th item is (B, F_i), no padding
        # t: list[Tensor], i-th item is (B,)
        # p: (B, k) PHATE coords for x[phate_omic] in this batch, or None
        z_shared = []
        z_specific = []
        mse_loss = 0
        kl_loss = 0
        detec_loss = 0
        for i in range(self.omic_num):
            z_i, kl_loss_i = self.encoder[i](x[i])
            # z_i[batch,all_dim]
            z_shared_i = z_i[:, : self.z_dim]
            z_specific_i = z_i[:, self.z_dim :]
            z_shared.append(z_shared_i)
            z_specific.append(z_specific_i)
            z_dec = (
                torch.cat([z_i, x[i][:, -self.n_batches :]], dim=-1)
                if self.n_batches
                else z_i
            )
            x_pred = self.decoder[i](z_dec)
            label_i = torch.full(
                (z_shared_i.shape[0],), i, dtype=torch.long, device=z_shared_i.device
            )
            specific_target = z_specific_i.detach() if self.detach_detec_target else z_specific_i
            shared_target = z_shared_i.detach() if self.detach_detec_target else z_shared_i
            detec_loss_i_1 = self.detec_1(z_shared_i, specific_target, self.lambda_adv)
            detec_loss_i_2 = self.detec_2(z_specific_i, shared_target, self.lambda_adv)
            detec_loss_i = detec_loss_i_1 + detec_loss_i_2

            mse_loss = mse_loss + mse(x_pred, x[i][:, : x_pred.shape[1]])
            kl_loss = kl_loss + kl_loss_i
            detec_loss = detec_loss + detec_loss_i

        phate_loss = torch.zeros((), device=z_shared[0].device)
        if p is not None:
            phate_loss = phate_align(z_shared[self.phate_omic], p, t[self.phate_omic])

        ot_loss = (
            ot_align(z_shared, t, self.ot_blur)
            if self.use_ot
            else torch.zeros((), device=z_shared[0].device)
        )

        return {
            "z_shared": z_shared,
            "z_specific": z_specific,
            "mse_loss": mse_loss,
            "kl_loss": kl_loss,
            "detec_loss": detec_loss,
            "phate_loss": phate_loss,
            "ot_loss": ot_loss,
        }
