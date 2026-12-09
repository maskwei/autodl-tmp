"""TopK sparse autoencoder (Gao et al. 2024 style) with the interface the rest of the
project expects from ``dictionary_learning.AutoEncoder``:

    sae.encode(x) -> z          [..., dict_size], exactly <= k nonzero per token
    sae.decode(z) -> x_hat      in the ORIGINAL activation scale
    sae(x, output_features=False)
    sae.decoder.weight          [activation_dim, dict_size], unit-norm columns
    sae.activation_dim, sae.dict_size

Inputs are internally multiplied by ``input_scale`` (chosen so that
E||x * s||^2 = activation_dim on the training activations) and outputs divided by
it, so the stored model works directly on raw post-LayerNorm activations.

TopK selection uses a threshold mask (``torch.where``), not ``scatter``, so it is
allowed under ``torch.use_deterministic_algorithms(True)``.  Gradients flow
through the selected pre-activations only (straight piecewise-linear map), which
keeps every operator of the explicit Module-Aware graph slice-local.
"""
import hashlib
import torch
from torch import nn

ARCH = 'topk'


class TopKSAE(nn.Module):
    def __init__(self, activation_dim, dict_size, k):
        super().__init__()
        self.activation_dim = int(activation_dim)
        self.dict_size = int(dict_size)
        self.encoder = nn.Linear(self.activation_dim, self.dict_size, bias=True)
        self.decoder = nn.Linear(self.dict_size, self.activation_dim, bias=False)
        self.b_dec = nn.Parameter(torch.zeros(self.activation_dim))
        self.register_buffer('k', torch.tensor(int(k)))
        self.k_int = int(k)            # Python int: encode() must not read tensors/shapes in Python (nnsight)
        self.register_buffer('input_scale', torch.tensor(1.))
        with torch.no_grad():
            w = torch.randn(self.activation_dim, self.dict_size)
            w /= w.norm(dim=0, keepdim=True)
            self.decoder.weight.copy_(w)
            self.encoder.weight.copy_(w.t())
            self.encoder.bias.zero_()

    def pre_activation(self, x):
        return torch.relu(self.encoder(x * self.input_scale - self.b_dec))

    @staticmethod
    def keep_top(pre, k):
        """Keep the k largest entries of the last axis (k: Python int <= width).

        Only tensor operations, no Python-level reads of shapes or values: the official
        SFC ablation (feature-circuits ablation.run_with_ablations) calls encode() on
        nnsight proxies inside a trace, where e.g. ``min(k, pre.shape[-1])`` fails.
        pre * 1[pre >= thr] is exactly torch.where(pre >= thr, pre, 0) for pre >= 0."""
        thr = pre.topk(int(k), dim=-1).values[..., -1:]
        return torch.mul(pre, torch.ge(pre, thr).type_as(pre))

    def encode(self, x):
        return self.keep_top(self.pre_activation(x), self.k_int)

    def decode_scaled(self, z):
        return self.decoder(z) + self.b_dec

    def decode(self, z):
        return self.decode_scaled(z) / self.input_scale

    def forward(self, x, output_features=False):
        z = self.encode(x)
        x_hat = self.decode(z)
        return (x_hat, z) if output_features else x_hat

    @torch.no_grad()
    def normalize_decoder(self):
        w = self.decoder.weight
        w /= w.norm(dim=0, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def remove_parallel_decoder_grad(self):
        """Keep the decoder columns on the unit sphere: drop the radial gradient component.

        Must run without autograd: ``g * w`` involves the trainable weight, and recording
        it would attach a graph (one decoder-sized tensor per step) to ``weight.grad``."""
        w, g = self.decoder.weight, self.decoder.weight.grad
        if g is not None:
            g -= (g * w).sum(0, keepdim=True) * w

    @torch.no_grad()
    def fold_scale(self):
        """Fold input_scale into the weights (exactly the same function afterwards).

        W_enc(s x - b) = (s W_enc)(x - b/s);  (W_dec z + b)/s = (W_dec/s) z + b/s.
        Afterwards decoder() and b_dec live in the RAW activation space, which
        code that edits single coordinates through ``sae.decoder`` relies on
        (feature_ablation.ablate_nodes, validate_noop)."""
        s = float(self.input_scale)
        if s == 1.:
            return
        self.encoder.weight.mul_(s)
        self.b_dec.div_(s)
        self.decoder.weight.div_(s)
        self.input_scale.fill_(1.)

    def payload(self):
        return {'arch': ARCH, 'state_dict': {k: v.detach().cpu() for k, v in self.state_dict().items()},
                'activation_dim': self.activation_dim, 'dict_size': self.dict_size, 'k': int(self.k),
                'input_scale': float(self.input_scale)}


def load_any_sae(completion, model_metadata, device):
    """Load an old ReLU/L1 SAE (``train_sae.load_sae``) or a TopK SAE, hash checked."""
    if completion.get('arch') != ARCH:
        from .train_sae import load_sae
        return load_sae(completion, model_metadata, device)
    from .io_utils import ROOT
    from .result_paths import result_path
    if completion['model_fingerprint'] != model_metadata['model_fingerprint']:
        raise ValueError('SAE/model/tokenizer fingerprint mismatch')
    path = result_path(ROOT / completion['best_checkpoint'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != completion['checkpoint_sha256']:
        raise ValueError(f'TopK SAE checkpoint content hash mismatch: {path}')
    payload = torch.load(path, map_location=device, weights_only=True)
    sae = TopKSAE(payload['activation_dim'], payload['dict_size'], payload['k']).to(device)
    sae.load_state_dict(payload['state_dict'])
    return sae.eval().requires_grad_(False)


def sae_set_root(base, sae_set=None):
    """Run root of the original SAEs (sae_set None, e.g. results/bert/bert_sst2) or of a
    TopK set: results/bert_topk/<run name>/<sae_set> (same internal layout)."""
    return base if not sae_set else base.parents[1] / 'bert_topk' / base.name / sae_set


def completion_path(base, cfg, layer, sae_set=None):
    return sae_set_root(base, sae_set) / 'checkpoints' / f"layer_{layer:02d}_{cfg['sae_hook']}" / 'complete.json'


def quality_path(base, sae_set=None):
    return sae_set_root(base, sae_set) / 'sae_quality.json'
