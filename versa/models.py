from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import spec as S


@dataclass
class ModelConfig:
    d_model: int = 384
    n_head: int = 6
    d_ff: int = 1536
    n_layer: int = 4
    d_dec: int = 768
    n_dec_layer: int = 4
    d_pos: int = 64
    d_z: int = 32
    d_flow: int = 512
    n_flow_layer: int = 4
    dropout: float = 0.1


def mlp(sizes, out_act=False, drop=0.0):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or out_act:
            layers.append(nn.GELU())
            if drop:
                layers.append(nn.Dropout(drop))
    return nn.Sequential(*layers)


class Embedder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.state = nn.Embedding(S.NPOS * S.NVAL, d)
        self.tool = nn.Embedding(S.NTOOL, d)
        self.arg0 = nn.Embedding(S.NARG, d)
        self.arg1 = nn.Embedding(S.NARG, d)
        pos_ids = torch.arange(S.NPOS).view(1, S.NPOS) * S.NVAL
        self.register_buffer("pos_offset", pos_ids, persistent=False)

    def state_vec(self, st, mask):
        idx = self.pos_offset + st.long()
        e = self.state(idx)
        return (e * mask.unsqueeze(-1)).sum(1)

    def action_vec(self, act):
        return (
            self.tool(act[..., 0].long())
            + self.arg0(act[..., 1].long())
            + self.arg1(act[..., 2].long())
        )


class EvidenceEmbedder(Embedder):
    def __init__(self, cfg):
        super().__init__(cfg)
        d = cfg.d_model
        self.resp = nn.Embedding(S.NRESP, d)
        self.stepe = nn.Embedding(16, d)
        self.obs_type = nn.Parameter(torch.zeros(d))
        self.nobs = nn.Embedding(S.NPOS + 1, d)

    def obs_vec(self, obs_pos, obs_val):
        valid = obs_pos >= 0
        p = obs_pos.clamp(min=0).long()
        idx = p * S.NVAL + obs_val.long()
        e = self.state(idx)
        e = e * valid.unsqueeze(-1).float()
        v = e.sum(1) + self.obs_type
        return v + self.nobs(valid.sum(1).long())


class ContextEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, emb: EvidenceEmbedder):
        super().__init__()
        self.emb = emb
        d = cfg.d_model
        self.tok = mlp([5 * d, 2 * d, d], drop=cfg.dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_head,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(layer, cfg.n_layer, enable_nested_tensor=False)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.ln = nn.LayerNorm(d)

    def forward(self, ev, pos_mask):
        B, E = ev["act"].shape[:2]
        pm = pos_mask.unsqueeze(1).expand(B, E, S.NPOS).reshape(B * E, S.NPOS)
        sv = self.emb.state_vec(ev["st"].reshape(B * E, S.NPOS), pm)
        av = self.emb.action_vec(ev["act"].reshape(B * E, 3))
        rv = self.emb.resp(ev["resp"].reshape(B * E).long())
        ov = self.emb.obs_vec(ev["obs_pos"].reshape(B * E, -1), ev["obs_val"].reshape(B * E, -1))
        tv = self.emb.stepe(ev["stepi"].reshape(B * E).long())
        tok = self.tok(torch.cat([sv, av, rv, ov, tv], -1)).view(B, E, -1)
        cls = self.cls.expand(B, 1, -1)
        x = torch.cat([cls, tok], 1)
        pad = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~ev["mask"]],
            1,
        )
        h = self.enc(x, src_key_padding_mask=pad)
        return self.ln(h[:, 0])


class TransitionDecoder(nn.Module):
    def __init__(self, cfg: ModelConfig, emb: Embedder):
        super().__init__()
        self.emb = emb
        d = cfg.d_model
        dd = cfg.d_dec
        self.inp = nn.Linear(3 * d + cfg.d_z, dd)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(dd), nn.Linear(dd, dd), nn.GELU(), nn.Linear(dd, dd))
                for _ in range(cfg.n_dec_layer)
            ]
        )
        self.ln = nn.LayerNorm(dd)
        self.resp_head = nn.Linear(dd, S.NRESP)
        self.pos_emb = nn.Embedding(S.NPOS, cfg.d_pos)
        self.pos_mlp = mlp([dd + cfg.d_pos, 256, 256], out_act=True)
        self.val_head = nn.Linear(256, S.NVAL_HEAD)
        self.mode_head = nn.Linear(256, S.NMODE)
        self.dly_head = nn.Linear(256, S.NDELAY)
        self.register_buffer("pos_ids", torch.arange(S.NPOS), persistent=False)

    def forward(self, st_true, act, z, pos_mask):
        sv = self.emb.state_vec(st_true, pos_mask)
        av = self.emb.action_vec(act)
        tv = self.emb.tool(act[..., 0].long())
        h = self.inp(torch.cat([sv, av, tv, z], -1))
        for b in self.blocks:
            h = h + b(h)
        h = self.ln(h)
        B = h.shape[0]
        pe = self.pos_emb(self.pos_ids).unsqueeze(0).expand(B, S.NPOS, -1)
        hp = self.pos_mlp(torch.cat([h.unsqueeze(1).expand(B, S.NPOS, -1), pe], -1))
        return (
            self.resp_head(h),
            self.val_head(hp),
            self.mode_head(hp),
            self.dly_head(hp),
        )


class FlowHead(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.latent_dim = cfg.d_z
        self.tau_emb = mlp([1, 64, 64], out_act=True)
        dims = [cfg.d_z + 64 + cfg.d_model] + [cfg.d_flow] * (cfg.n_flow_layer - 1)
        self.net = mlp(dims + [cfg.d_z])

    def forward(self, z, tau, h):
        te = self.tau_emb(tau.view(-1, 1))
        return self.net(torch.cat([z, te, h], -1))

    def sample(self, h, generator):
        n_particles, n_steps = 256, 8
        B, d = h.shape[0], self.latent_dim
        hh = h.unsqueeze(1).expand(B, n_particles, h.shape[-1]).reshape(-1, h.shape[-1])
        z = torch.randn(B * n_particles, d, device=h.device, dtype=h.dtype, generator=generator)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            tau = torch.full((B * n_particles,), i * dt, device=h.device, dtype=h.dtype)
            z = z + dt * self(z, tau, hh)
        return z.view(B, n_particles, d)


class RuleEmbedding(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(size, cfg.d_z) for size in S.LEVELS])
        for table in self.emb:
            nn.init.normal_(table.weight, std=0.5)
        self.ln = nn.LayerNorm(cfg.d_z)

    def forward(self, axes):
        z = self.emb[0](axes[:, 0].long())
        for i in range(1, len(S.LEVELS)):
            z = z + self.emb[i](axes[:, i].long())
        return self.ln(z)


def encode_history(history, device):
    length = 16
    evidence = {
        "st": np.zeros((1, length, S.NPOS), dtype=int),
        "act": np.zeros((1, length, 3), dtype=int),
        "resp": np.zeros((1, length), dtype=int),
        "obs_pos": np.full((1, length, 4), -1),
        "obs_val": np.zeros((1, length, 4), dtype=int),
        "stepi": np.zeros((1, length), dtype=int),
        "mask": np.zeros((1, length), dtype=bool),
    }
    records = [r for r in history if r["tool"] != S.READ_CONFIG]
    for i, record in enumerate(records):
        evidence["st"][0, i] = record["state"]
        evidence["act"][0, i] = (record["tool"], record["a0"], record["a1"])
        evidence["resp"][0, i] = record["resp"]
        evidence["stepi"][0, i] = record["step"]
        evidence["mask"][0, i] = True
        for j, (pos, value) in enumerate(record["obs"][:4]):
            evidence["obs_pos"][0, i, j] = pos
            evidence["obs_val"][0, i, j] = value
    return {key: torch.as_tensor(value, device=device) for key, value in evidence.items()}


class Transition(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.decoder = TransitionDecoder(cfg, Embedder(cfg))
        self.law_emb = RuleEmbedding(cfg)


class Posterior(nn.Module):
    def __init__(self, cfg, airline, joint=False):
        super().__init__()
        self.encoder = ContextEncoder(cfg, EvidenceEmbedder(cfg))
        if joint:
            self.decoder = TransitionDecoder(cfg, self.encoder.emb)
        if airline:
            self.law_emb = RuleEmbedding(cfg)
        self.head = FlowHead(cfg)

    def forward(self, history, mask, codes, seed):
        evidence = encode_history(history, mask.device)
        with torch.autocast("cuda", dtype=torch.float16):
            context = self.encoder(evidence, mask[None])
        generator = torch.Generator(device=mask.device).manual_seed(seed)
        particles = self.head.sample(context.float(), generator)[0]
        nearest = torch.cdist(particles, codes).argmin(1)
        counts = torch.bincount(nearest, minlength=len(codes))
        return counts.double().cpu().numpy() / len(particles)


def load_models(directory, airline):
    cfg = ModelConfig()
    transition = Transition(cfg)
    posterior = Posterior(cfg, airline)
    for name, model in [("transition", transition), ("posterior", posterior)]:
        state = torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.cuda().eval()
    axes = torch.as_tensor(S.RULES, device="cuda")
    codes = transition.law_emb(axes)
    projection = posterior.law_emb(axes) if airline else codes
    return transition.decoder, codes, posterior, projection
