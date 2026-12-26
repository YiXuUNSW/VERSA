import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from versa.dataset import Dataset
from versa.losses import objective
from versa.models import ModelConfig, Posterior, Transition

ROOT = Path(__file__).resolve().parent
SEED = 0


def learning_rate(step, total, airline):
    warmup = 1000 if airline else 200
    if step < warmup:
        return 3e-4 * (step if airline else step + 1) / warmup
    fraction = (step - warmup) / (total - warmup)
    return 3e-4 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * fraction)))


def initialize(output, airline, posterior):
    cfg = ModelConfig()
    if airline:
        joint = Posterior(cfg, True, joint=True)
        if posterior:
            return joint.cuda(), None
        model = Transition(cfg)
        state = joint.state_dict()
        model.load_state_dict({k: state[k] for k in model.state_dict()})
        return model.cuda(), None
    rules = None
    if posterior:
        transition = Transition(cfg)
        transition.load_state_dict(torch.load(output / "transition.pt", weights_only=True))
        rules = transition.law_emb.requires_grad_(False).cuda()
        torch.manual_seed(SEED * 1000 + 2)
        model = Posterior(cfg, False)
    else:
        model = Transition(cfg)
        model.law_emb.requires_grad_(False)
    name = "posterior" if posterior else "transition"
    pretrained = ROOT / "checkpoints" / "pretrained"
    model.load_state_dict(torch.load(pretrained / f"{name}.pt", weights_only=True))
    return model.cuda(), rules


@torch.no_grad()
def validate(dataset, model, loss):
    model.eval()
    rng = np.random.default_rng(12345)
    values = []
    with torch.autocast("cuda", dtype=torch.float16):
        for _ in range(8):
            values.append(loss(dataset.sample(rng, validation=True)))
    model.train()
    result = torch.stack(values).double().mean().item()
    if not math.isfinite(result):
        raise FloatingPointError("Non-finite validation loss")
    return result


def finite(state):
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise FloatingPointError("Non-finite parameters")


def train(domain, component):
    airline = domain == "airline"
    posterior = component == "posterior"
    total = 10000 if airline else 8000
    directory = ROOT / "outputs" / "data" / domain
    output = ROOT / "outputs" / "checkpoints" / domain
    output.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(directory, airline)
    torch.manual_seed(SEED * 1000 + (0 if airline else 11))
    rng = np.random.default_rng(SEED if airline else SEED + 7)
    model, rules = initialize(output, airline, posterior)
    live = dict(model.named_parameters())
    trainable = [k for k, p in live.items() if p.requires_grad]
    if posterior:
        trainable.sort(key=lambda name: not name.startswith("encoder.emb."))
    params = [live[k] for k in trainable]
    optimizer = torch.optim.AdamW(params, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    initial = {k: p.detach().clone() for k, p in live.items()}
    ema = {k: p.clone() for k, p in initial.items()}
    shadow = [ema[k] for k in trainable]
    best = math.inf
    skipped = 0
    selected = 0
    interval = (1000 if posterior else 2000) if airline else 4000

    def loss(batch):
        return objective(model, batch, airline, posterior, rules)

    def log(step, **fields):
        print(json.dumps(dict(step=step, **fields), allow_nan=False), flush=True)

    if not airline:
        log(0, validation=validate(dataset, model, loss))
    for step in range(total):
        lr = learning_rate(step, total, airline)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            value = loss(dataset.sample(rng))
        if not torch.isfinite(value):
            raise FloatingPointError(f"Non-finite training loss at step {step}")
        scale = scaler.get_scale()
        scaler.scale(value).backward()
        scaler.unscale_(optimizer)
        if step == 0 and any(p.grad is None for p in params):
            raise RuntimeError("Missing gradient")
        try:
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
        except RuntimeError as error:
            bad = [k for k in trainable if not torch.isfinite(live[k].grad).all()]
            if not bad:
                raise
            skipped += 1
            scaler.update()
            log(
                step + 1,
                loss=value.item(),
                lr=lr,
                scale=scale,
                next_scale=scaler.get_scale(),
                norm=str(
                    float(torch.linalg.vector_norm(torch.stack([live[k].grad.norm() for k in bad])))
                ),
                nonfinite=bad,
                skipped=skipped,
            )
            if not 0 < scaler.get_scale() < scale:
                raise FloatingPointError("AMP scale did not decrease") from error
        else:
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                torch._foreach_mul_(shadow, 0.999)
                torch._foreach_add_(shadow, params, alpha=1 - 0.999)
            log(step + 1, loss=value.item(), norm=norm, scale=scale, lr=lr, skipped=skipped)
        if (step + 1) % interval:
            continue
        if airline:
            with torch.random.fork_rng(devices=[0], enabled=not posterior):
                validation = validate(dataset, model, loss)
        else:
            saved = {k: v.detach().clone() for k, v in live.items()}
            model.load_state_dict(ema)
            validation = validate(dataset, model, loss)
            model.load_state_dict(saved)
        log(step + 1, validation=validation)
        if (airline and step + 1 == total) or (not airline and validation <= best):
            finite(ema)
            best, selected = validation, step + 1
            state = {
                k: v.cpu() for k, v in ema.items() if not (posterior and k.startswith("decoder."))
            }
            torch.save(state, output / f"{component}.pt")
    finite(live)
    finite(ema)
    changed = [k for k, p in live.items() if not torch.equal(p, initial[k])]
    updates = {int(optimizer.state[p]["step"]) for p in params}
    if set(changed) != set(trainable) or updates != {total - skipped} or not selected:
        raise RuntimeError("Unexpected parameter updates")
    log(
        total,
        selected=selected,
        skipped=skipped,
        updates=total - skipped,
        changed=len(changed),
        parameters=sum(p.numel() for p in params),
        finite=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["retail", "airline"])
    parser.add_argument("--component", choices=["transition", "posterior"])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA GPU.")
    for component in [args.component] if args.component else ["transition", "posterior"]:
        train(args.domain, component)
