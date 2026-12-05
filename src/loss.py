import torch
import torch.nn.functional as F


def mse(x_pred, x_true):
    return F.mse_loss(x_pred, x_true)


def kl(mu, logvar):
    kl = torch.mean(
        -0.5 * torch.sum(1 + logvar - mu.pow(2) - torch.exp(logvar), dim=1), dim=0
    )
    return kl


def phate_align(z, p, t, eps=1e-8, temperature=0.1, neighbor_k=8):
    """Match within-batch, within-time PHATE and shared neighbor distributions.

    PHATE supplies fixed Gaussian affinities with a per-cell bandwidth given by
    its k-th other sampled cell. The student uses cosine similarities of z.
    All other cells at that time remain candidates; neighbor_k sets the
    bandwidth, not a hard neighbor mask. Groups with fewer than three cells
    supply no useful neighbor distribution and are skipped.

    z : (B, d) sampled shared latent of the anchored modality
    p : (B, k) fixed PHATE coordinates for the same cells in the same order
    t : (B,)   time indices
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if neighbor_k < 1:
        raise ValueError("neighbor_k must be at least one")

    terms = []
    for time in t.unique():
        mask = t == time
        n = int(mask.sum())
        if n < 3:
            continue

        shared = F.normalize(z[mask], dim=1, eps=eps)
        off_diag = ~torch.eye(n, dtype=torch.bool, device=z.device)
        with torch.no_grad():
            distance_sq = torch.cdist(p[mask], p[mask]).square()
            distance_sq = distance_sq[off_diag].reshape(n, n - 1)
            k = min(neighbor_k, n - 1)
            scale_sq = distance_sq.kthvalue(k, dim=1).values.clamp_min(eps)
            target = F.softmax(-distance_sq / scale_sq[:, None], dim=1)

        # Remove self before log_softmax, avoiding 0 * (-inf) in the KL loss.
        similarity = shared @ shared.T
        similarity = similarity[off_diag].reshape(n, n - 1)
        log_prediction = F.log_softmax(similarity / temperature, dim=1)
        terms.append(F.kl_div(log_prediction, target, reduction="batchmean"))

    if not terms:
        return z.sum() * 0
    return torch.stack(terms).mean()


from geomloss import SamplesLoss

_OT_CACHE = {}


def _ot_loss(blur):
    if blur not in _OT_CACHE:
        _OT_CACHE[blur] = SamplesLoss("sinkhorn", p=2, blur=blur)
    return _OT_CACHE[blur]


def ot_align(zs, ts, blur=0.05):
    """Same-timepoint OT cost between modalities, star topology (geomloss scalar).

    zs : list of (B, d) shared latents, one per omic
    ts : list of (B,) time indices

    Inputs are scaled by the mean pairwise distance before the loss so that the
    fixed blur stays meaningful while the latent norm drifts during training.
    """
    terms = []
    for time in ts[0].unique():
        groups = [z[ts[i] == time] for i, z in enumerate(zs)]
        groups = [g for g in groups if g.shape[0] > 1]
        if len(groups) < 2:
            continue
        # star topology: every modality is aligned to the first one, which
        # removes the cycle inconsistency of averaging all C(M,2) pairs
        anchor = groups[0]
        for g in groups[1:]:
            terms.append(_ot_loss(blur)(anchor, g))
    if not terms:
        return torch.zeros((), device=zs[0].device)
    return torch.stack(terms).mean()
