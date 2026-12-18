"""GraphINR-IDS PyTorch model architecture and training objective (Section 4).

Components:
  - SpectralGraphEncoder: Laplacian eigenvector lookup + [u_src || u_dst || u_src*u_dst]
  - TemporalEncoder: multi-frequency sinusoidal positional encoding (1 Hz - 10 kHz)
  - SIRENLayer / SIRENNetwork: sinusoidal implicit neural representation
  - HierarchicalFrequencyDecomposition (HFD): dual-branch low/high-omega SIREN + gate
  - GraphConditionedModulation (GCM): 2-layer GAT + bounded FiLM modulation
  - GraphINRIDS: unified network state field
  - GraphINRLoss: Huber reconstruction + normalised Frobenius weight penalty + variance compactness
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class SIRENLayer(nn.Module):
    """Single SIREN layer: y = sin(omega_0 * (W x + b)) with Sitzmann et al. init."""

    def __init__(self, in_features: int, out_features: int, omega_0: float = 30.0, is_first: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self._init_weights()

    def _init_weights(self) -> None:
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.in_features
            else:
                bound = math.sqrt(6.0 / self.in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)
            if self.linear.bias is not None:
                self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SIRENNetwork(nn.Module):
    """Multi-layer SIREN reconstruction backbone (Eq. 13-15)."""

    def __init__(
        self,
        input_dim: int = 164,
        hidden_dim: int = 256,
        hidden_layers: int = 6,
        output_dim: int = 36,
        omega_0: float = 30.0,
        gradient_checkpointing: bool = False,
        checkpoint_every: int = 2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.output_dim = output_dim
        self.omega_0 = omega_0
        self.use_checkpointing = gradient_checkpointing
        self.checkpoint_every = checkpoint_every

        layers = [SIRENLayer(input_dim, hidden_dim, omega_0=omega_0, is_first=True)]
        for _ in range(hidden_layers - 1):
            layers.append(SIRENLayer(hidden_dim, hidden_dim, omega_0=omega_0, is_first=False))
        self.siren_layers = nn.ModuleList(layers)

        self.output_layer = nn.Linear(hidden_dim, output_dim)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_dim) / omega_0
            self.output_layer.weight.uniform_(-bound, bound)
            if self.output_layer.bias is not None:
                self.output_layer.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor, modulation_params=None) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.siren_layers):
            if self.use_checkpointing and self.training and i % self.checkpoint_every == 0:
                h = checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
            if modulation_params is not None and i < len(modulation_params):
                gamma, beta = modulation_params[i]
                h = gamma * h + beta
        return self.output_layer(h)


class SpectralGraphEncoder(nn.Module):
    """Edge positional encoding from precomputed Laplacian eigenvectors (Eq. 10)."""

    def __init__(self, num_nodes: int, spectral_k: int = 32):
        super().__init__()
        self.num_nodes = num_nodes
        self.spectral_k = spectral_k
        self.edge_encoding_dim = 3 * spectral_k
        self.register_buffer("eigenvectors", torch.zeros(num_nodes, spectral_k, dtype=torch.float32))

    def set_eigenvectors(self, eigvec: np.ndarray) -> None:
        if eigvec.shape != (self.num_nodes, self.spectral_k):
            raise ValueError(f"Expected ({self.num_nodes}, {self.spectral_k}), got {eigvec.shape}")
        self.eigenvectors.copy_(torch.from_numpy(eigvec).float().to(self.eigenvectors.device))

    def forward(self, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        u_src = self.eigenvectors[src_idx]
        u_dst = self.eigenvectors[dst_idx]
        return torch.cat([u_src, u_dst, u_src * u_dst], dim=1)


class TemporalEncoder(nn.Module):
    """Multi-scale sinusoidal encoding of continuous capture time (Eq. 12)."""

    def __init__(self, num_frequencies: int = 16, freq_min: float = 1.0, freq_max: float = 10000.0):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.encoding_dim = 2 * num_frequencies
        log_freqs = torch.linspace(math.log(freq_min), math.log(freq_max), num_frequencies)
        self.register_buffer("omega", 2.0 * math.pi * torch.exp(log_freqs))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(1)
        phase = t * self.omega.unsqueeze(0)
        return torch.cat([torch.sin(phase), torch.cos(phase)], dim=1)


class HierarchicalFrequencyDecomposition(nn.Module):
    """Dual-branch SIREN (low/high omega) combined by input-conditioned per-feature gate (Eq. 19-20)."""

    def __init__(
        self,
        input_dim: int = 164,
        hidden_dim: int = 256,
        hidden_layers: int = 6,
        output_dim: int = 36,
        low_omega: float = 10.0,
        high_omega: float = 60.0,
        attention_dim: int = 64,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.low_freq_branch = SIRENNetwork(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            output_dim=output_dim,
            omega_0=low_omega,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.high_freq_branch = SIRENNetwork(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            hidden_layers=hidden_layers,
            output_dim=output_dim,
            omega_0=high_omega,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.attention_net = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.ReLU(),
            nn.Linear(attention_dim, attention_dim),
            nn.ReLU(),
            nn.Linear(attention_dim, output_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, low_modulation_params=None, high_modulation_params=None) -> torch.Tensor:
        low_out = self.low_freq_branch(x, modulation_params=low_modulation_params)
        high_out = self.high_freq_branch(x, modulation_params=high_modulation_params)
        alpha = self.attention_net(x)
        return alpha * low_out + (1.0 - alpha) * high_out


class GraphAttentionLayer(nn.Module):
    """Lightweight graph attention layer using pure PyTorch scatter ops."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Linear(out_dim, 1, bias=False)
        self.a_dst = nn.Linear(out_dim, 1, bias=False)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.W(x)
        if edge_index.numel() == 0:
            return F.elu(h)
        src, dst = edge_index[0], edge_index[1]
        e = self.leaky_relu(self.a_src(h)[src] + self.a_dst(h)[dst]).squeeze(-1)
        out = torch.zeros_like(h)
        counts = torch.zeros(x.size(0), 1, device=x.device, dtype=h.dtype)
        out.index_add_(0, dst, h[src] * torch.sigmoid(e).unsqueeze(1))
        counts.index_add_(0, dst, torch.ones(src.size(0), 1, device=x.device, dtype=h.dtype))
        out = out / counts.clamp(min=1.0)
        return F.elu(out + h)


class GraphConditionedModulation(nn.Module):
    """2-layer GAT + bounded FiLM scale/shift generators (Eq. 21, eta=0.1)."""

    def __init__(
        self,
        spectral_k: int = 32,
        gnn_hidden: int = 128,
        gnn_layers: int = 2,
        siren_hidden: int = 256,
        num_modulated_layers: int = 6,
        eta: float = 0.1,
    ):
        super().__init__()
        self.num_modulated_layers = num_modulated_layers
        self.eta = eta
        self.gnn_layers_list = nn.ModuleList([GraphAttentionLayer(spectral_k, gnn_hidden)])
        for _ in range(gnn_layers - 1):
            self.gnn_layers_list.append(GraphAttentionLayer(gnn_hidden, gnn_hidden))

        self.film_generators = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * gnn_hidden, siren_hidden),
                nn.ReLU(),
                nn.Linear(siren_hidden, 2 * siren_hidden),
            )
            for _ in range(num_modulated_layers)
        ])

    def compute_node_features(self, spectral_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = spectral_embeddings
        for gnn_layer in self.gnn_layers_list:
            h = gnn_layer(h, edge_index)
        return h

    def get_modulation_params(self, node_features: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor):
        edge_feat = torch.cat([node_features[src_idx], node_features[dst_idx]], dim=1)
        modulation_params = []
        for film_gen in self.film_generators:
            gamma, beta = film_gen(edge_feat).chunk(2, dim=1)
            gamma = 1.0 + self.eta * torch.tanh(gamma)
            beta = self.eta * torch.tanh(beta)
            modulation_params.append((gamma, beta))
        return modulation_params


class GraphINRIDS(nn.Module):
    """Full GraphINR-IDS network state field (Eq. 8)."""

    def __init__(self, cfg: dict, num_nodes: int):
        super().__init__()
        self.cfg = cfg
        self.spectral_encoder = SpectralGraphEncoder(
            num_nodes=num_nodes,
            spectral_k=cfg["graph"]["spectral_k"],
        )
        self.temporal_encoder = TemporalEncoder(
            num_frequencies=cfg["temporal"]["num_frequencies"],
            freq_min=cfg["temporal"]["freq_min"],
            freq_max=cfg["temporal"]["freq_max"],
        )

        siren_cfg = cfg["siren"]
        input_dim = siren_cfg["input_dim"]
        hidden_dim = siren_cfg["hidden_dim"]
        hidden_layers = siren_cfg["hidden_layers"]
        output_dim = siren_cfg["output_dim"]

        hfd_cfg = cfg["hfd"]
        gcm_cfg = cfg["gcm"]
        if hfd_cfg["enabled"]:
            self.siren = HierarchicalFrequencyDecomposition(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                hidden_layers=hidden_layers,
                output_dim=output_dim,
                low_omega=hfd_cfg["low_omega"],
                high_omega=hfd_cfg["high_omega"],
                attention_dim=hfd_cfg["attention_dim"],
                gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
            )
        else:
            self.siren = SIRENNetwork(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                hidden_layers=hidden_layers,
                output_dim=output_dim,
                omega_0=siren_cfg["omega_0"],
                gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
                checkpoint_every=cfg["training"]["checkpoint_layers"],
            )

        self.use_gcm = gcm_cfg["enabled"]
        if self.use_gcm:
            self.gcm = GraphConditionedModulation(
                spectral_k=cfg["graph"]["spectral_k"],
                gnn_hidden=gcm_cfg["gnn_hidden_dim"],
                gnn_layers=gcm_cfg["gnn_layers"],
                siren_hidden=hidden_dim,
                num_modulated_layers=hidden_layers,
            )
            self.register_buffer("edge_index", torch.zeros(2, 0, dtype=torch.long))
        self._gcm_node_features: Optional[torch.Tensor] = None

    def set_graph_data(self, eigenvectors: np.ndarray, edge_index: Optional[np.ndarray] = None) -> None:
        self.spectral_encoder.set_eigenvectors(eigenvectors)
        if edge_index is not None and self.use_gcm:
            device = self.spectral_encoder.eigenvectors.device
            self.register_buffer("edge_index", torch.from_numpy(edge_index).long().to(device))
        self._gcm_node_features = None

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        ei_key = f"{prefix}edge_index"
        if ei_key in state_dict and self.use_gcm:
            self.register_buffer("edge_index", torch.empty_like(state_dict[ei_key]))
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _build_coordinate(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        graph_enc = self.spectral_encoder(batch["src_idx"], batch["dst_idx"])
        temporal_enc = self.temporal_encoder(batch["timestamp"])
        return torch.cat([graph_enc, temporal_enc, batch["features"]], dim=1)

    def _compute_gcm_features(self) -> Optional[torch.Tensor]:
        if not self.use_gcm:
            return None
        if self.training:
            return self.gcm.compute_node_features(self.spectral_encoder.eigenvectors, self.edge_index)
        if self._gcm_node_features is None:
            self._gcm_node_features = self.gcm.compute_node_features(
                self.spectral_encoder.eigenvectors, self.edge_index
            )
        return self._gcm_node_features

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        coordinate = self._build_coordinate(batch)
        modulation_params = None
        if self.use_gcm:
            node_features = self._compute_gcm_features()
            if node_features is not None:
                modulation_params = self.gcm.get_modulation_params(
                    node_features, batch["src_idx"], batch["dst_idx"]
                )

        if isinstance(self.siren, HierarchicalFrequencyDecomposition):
            prediction = self.siren(
                coordinate,
                low_modulation_params=modulation_params,
                high_modulation_params=modulation_params,
            )
        else:
            prediction = self.siren(coordinate, modulation_params=modulation_params)

        return {"prediction": prediction, "target": batch["features"], "coordinate": coordinate}

    def invalidate_gcm_cache(self) -> None:
        self._gcm_node_features = None

    @torch.no_grad()
    def export_numpy_weights(self) -> Dict[str, np.ndarray]:
        """Export model weights & precomputed graph/frequency tensors for pure-NumPy serving."""
        was_training = self.training
        self.eval()
        arrays: Dict[str, np.ndarray] = {
            "eigenvectors": self.spectral_encoder.eigenvectors.detach().cpu().numpy(),
            "omega": self.temporal_encoder.omega.detach().cpu().numpy(),
        }
        if self.use_gcm:
            node_feats = self.gcm.compute_node_features(
                self.spectral_encoder.eigenvectors, self.edge_index
            )
            arrays["gcm_node_features"] = node_feats.detach().cpu().numpy()
            for idx, fg in enumerate(self.gcm.film_generators):
                arrays[f"film_{idx}_w1"] = fg[0].weight.detach().cpu().numpy()
                arrays[f"film_{idx}_b1"] = fg[0].bias.detach().cpu().numpy()
                arrays[f"film_{idx}_w2"] = fg[2].weight.detach().cpu().numpy()
                arrays[f"film_{idx}_b2"] = fg[2].bias.detach().cpu().numpy()

        def dump_siren(prefix: str, net: SIRENNetwork) -> None:
            for idx, layer in enumerate(net.siren_layers):
                arrays[f"{prefix}_w_{idx}"] = layer.linear.weight.detach().cpu().numpy()
                arrays[f"{prefix}_b_{idx}"] = layer.linear.bias.detach().cpu().numpy()
            arrays[f"{prefix}_out_w"] = net.output_layer.weight.detach().cpu().numpy()
            arrays[f"{prefix}_out_b"] = net.output_layer.bias.detach().cpu().numpy()

        if isinstance(self.siren, HierarchicalFrequencyDecomposition):
            dump_siren("low", self.siren.low_freq_branch)
            dump_siren("high", self.siren.high_freq_branch)
            for j, linear_idx in enumerate((0, 2, 4)):
                lin = self.siren.attention_net[linear_idx]
                arrays[f"gate_w{j}"] = lin.weight.detach().cpu().numpy()
                arrays[f"gate_b{j}"] = lin.bias.detach().cpu().numpy()
        else:
            dump_siren("siren", self.siren)

        if was_training:
            self.train()
        return arrays


class HuberReconstructionLoss(nn.Module):
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.huber_loss(prediction, target, delta=self.delta, reduction="mean")


class LipschitzRegularization(nn.Module):
    """Normalised Frobenius weight penalty over rank>=2 matrices (Eq. 17)."""

    def __init__(self, weight: float = 1e-4):
        super().__init__()
        self.weight = weight

    def forward(self, model: nn.Module) -> torch.Tensor:
        reg = torch.tensor(0.0, device=next(model.parameters()).device)
        total_elems = 0
        for name, param in model.named_parameters():
            if "weight" in name and param.dim() >= 2:
                reg = reg + torch.sum(param ** 2)
                total_elems += param.numel()
        if total_elems == 0:
            return reg
        return self.weight * (reg / total_elems)


class CompactnessLoss(nn.Module):
    """Batch variance of per-sample squared reconstruction error (Eq. 18)."""

    def __init__(self, weight: float = 0.1):
        super().__init__()
        self.weight = weight

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        per_sample_err = ((prediction - target) ** 2).mean(dim=1)
        return self.weight * per_sample_err.var()


class GraphINRLoss(nn.Module):
    """Total training objective: J_H + lambda_W R_W + lambda_C R_C (Eq. 2)."""

    def __init__(self, huber_delta: float = 1.0, lipschitz_weight: float = 1e-4, compactness_weight: float = 0.1):
        super().__init__()
        self.reconstruction_loss = HuberReconstructionLoss(delta=huber_delta)
        self.lipschitz_reg = LipschitzRegularization(weight=lipschitz_weight)
        self.compactness_loss = CompactnessLoss(weight=compactness_weight)

    def forward(self, output: dict, model: nn.Module) -> dict:
        recon = self.reconstruction_loss(output["prediction"], output["target"])
        reg = self.lipschitz_reg(model)
        compact = self.compactness_loss(output["prediction"], output["target"])
        return {
            "total": recon + reg + compact,
            "reconstruction": recon,
            "regularization": reg,
            "compactness": compact,
        }


class Flows(torch.utils.data.Dataset):
    """PyTorch Dataset wrapping flow metadata tensors and graph/time coordinates."""

    def __init__(self, X: np.ndarray, s: np.ndarray, d: np.ndarray, t: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.s = torch.from_numpy(s).long()
        self.d = torch.from_numpy(d).long()
        self.t = torch.from_numpy(t).float()
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {
            "features": self.X[i],
            "src_idx": self.s[i],
            "dst_idx": self.d[i],
            "timestamp": self.t[i],
            "is_normal": self.y[i],
        }


def build_graphinr_config(
    n_features: int = 36,
    spectral_k: int = 32,
    num_frequencies: int = 16,
    freq_min: float = 1.0,
    freq_max: float = 10000.0,
    hidden_dim: int = 256,
    hidden_layers: int = 6,
    omega_0: float = 30.0,
    gcm: bool = True,
    gnn_layers: int = 2,
    gnn_hidden_dim: int = 128,
    hfd: bool = True,
    low_omega: float = 10.0,
    high_omega: float = 60.0,
    attention_dim: int = 64,
    epochs: int = 50,
    batch_size: int = 1024,
    lr: float = 5.0e-5,
    beta1: float = 0.9,
    beta2: float = 0.999,
    weight_decay: float = 1.0e-4,
    huber_delta: float = 1.0,
    lipschitz_reg: float = 1.0e-4,
    compactness_weight: float = 0.1,
    grad_clip: float = 1.0,
    seed: int = 0,
) -> dict:
    """Build unified GraphINR-IDS configuration dict matching paper Table 5."""
    edge_dim = 3 * spectral_k
    temp_dim = 2 * num_frequencies
    return {
        "graph": {"spectral_k": spectral_k, "max_nodes": 10000, "edge_encoding_dim": edge_dim},
        "temporal": {
            "num_frequencies": num_frequencies,
            "freq_min": freq_min,
            "freq_max": freq_max,
            "encoding_dim": temp_dim,
        },
        "siren": {
            "input_dim": edge_dim + temp_dim + n_features,
            "hidden_dim": hidden_dim,
            "hidden_layers": hidden_layers,
            "output_dim": n_features,
            "omega_0": omega_0,
        },
        "gcm": {
            "enabled": gcm,
            "gnn_layers": gnn_layers,
            "gnn_hidden_dim": gnn_hidden_dim,
            "modulation_type": "scale_shift",
        },
        "hfd": {
            "enabled": hfd,
            "low_omega": low_omega,
            "high_omega": high_omega,
            "attention_dim": attention_dim,
        },
        "training": {
            "optimizer": "adamw",
            "lr": lr,
            "beta1": beta1,
            "beta2": beta2,
            "weight_decay": weight_decay,
            "scheduler_T0": epochs,
            "scheduler_Tmult": 2,
            "batch_size": batch_size,
            "epochs": epochs,
            "loss": "huber",
            "huber_delta": huber_delta,
            "lipschitz_reg": lipschitz_reg,
            "compactness_weight": compactness_weight,
            "grad_clip": grad_clip,
            "gradient_checkpointing": False,
            "checkpoint_layers": 2,
        },
        "seed": seed,
    }


def resolve_device(pref: str = "auto") -> torch.device:
    """Select CUDA if requested/available, otherwise CPU."""
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)
