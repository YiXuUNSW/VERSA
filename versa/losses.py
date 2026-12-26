import torch
from torch.nn import functional as F

from . import spec as S


def masked_ce(logits, target, mask):
    losses = F.cross_entropy(logits.flatten(0, 1), target.flatten().long(), reduction="none")
    weights = mask.flatten()
    return (losses * weights).sum() / weights.sum().clamp(min=1)


def transition_loss(decoder, codes, query, active):
    noisy = codes + 0.1 * torch.randn_like(codes)
    count = len(query["act"]) // len(codes)
    mask = active.repeat_interleave(count, dim=0)
    response, value, mode, delay = decoder(
        query["st_true"], query["act"], noisy.repeat_interleave(count, dim=0), mask
    )
    changed = mask * (query["cval"] != S.NVAL)
    return (
        F.cross_entropy(response, query["resp"].long())
        + masked_ce(value, query["cval"], mask)
        + 0.5 * masked_ce(mode, query["cmode"], changed)
        + 0.5 * masked_ce(delay, query["cdly"], changed)
    )


def flow_loss(head, context, codes):
    target = codes.detach().float()
    noise = torch.randn_like(target)
    time = torch.rand(len(target), 1, device=target.device)
    interpolated = (1 - time) * noise + time * target
    velocity = head(interpolated, time, context.float())
    return F.mse_loss(velocity.float(), target - noise)


def objective(model, batch, airline, posterior, frozen_rules):
    evidence, query, active, axes = batch
    if posterior:
        context = model.encoder(evidence, active)
    codes = frozen_rules(axes) if frozen_rules is not None else model.law_emb(axes)
    if posterior and not airline:
        return flow_loss(model.head, context, codes)
    loss = transition_loss(model.decoder, codes, query, active)
    if posterior:
        loss = loss + flow_loss(model.head, context, codes)
    if airline:
        loss = loss + 1e-3 * codes.float().square().mean()
    return loss
