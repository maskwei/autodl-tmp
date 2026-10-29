"""BERT adapters to the unmodified official SFC IG and sparse edge routine.

No decoder/encoder matrix shortcut: attribution.jvp traces the real BERT path.
Sign throughout is reference-minus-clean, opposite to measured margin drop.
"""
from contextlib import ExitStack
import sys
import torch


class BertEdges:
    def __init__(self, model, tokenizer, saes, official_root):
        sys.path.insert(0, str(official_root))
        from nnsight import LanguageModel
        from loading_utils import Submodule
        from activation_utils import SparseAct
        from attribution import patching_effect, jvp
        self.SparseAct, self.patching_effect, self.jvp = SparseAct, patching_effect, jvp
        self.model, self.saes = model, saes
        self.wrapped = LanguageModel(model, tokenizer=tokenizer)
        self.submods = {l: Submodule(f"bert_attention_ln_{l}",
            self.wrapped.bert.encoder.layer[l].attention.output.LayerNorm) for l in saes}
        self.dictionaries = {self.submods[l]: s for l, s in saes.items()}

    def nodes(self, batch, layer, target, steps):
        from nnsight import apply
        from sfc_alti.sae_hooks import margin
        return self.patching_effect(batch, None, self.wrapped, [self.submods[layer]],
            self.dictionaries, lambda m: apply(margin, m.output.logits, target),
            method="ig", steps=steps)

    def edges(self, batch, source, target, coordinates, gradients, deltas, stop=()):
        from sfc_alti.sae_hooks import output_hook
        mask = self.SparseAct(act=torch.zeros_like(gradients.act, dtype=torch.bool),
            resc=torch.zeros_like(gradients.res[..., :1], dtype=torch.bool))
        for position, feature in coordinates:
            if feature is None:
                mask.resc[0, position, 0] = True
            else:
                mask.act[0, position, feature] = True
        # A frozen classifier still needs differentiable activations for the
        # official traced VJP. This leaf changes no values or model parameters.
        with output_hook(self.model.bert.embeddings, lambda x: x.requires_grad_(True)):
            result = self.jvp(batch, self.wrapped, self.dictionaries, self.submods[target],
                mask, self.submods[source], gradients, deltas,
                intermediate_stopgrads=[self.submods[l] for l in stop])
        return result.coalesce().detach()

    @torch.no_grad()
    def intervene(self, batch, source, position, feature, fraction, target, stop=()):
        """fraction=1 zero ablates a source; fraction=0 is exactly no-op.

        Features use the existing residual-preserving delta decoder semantics.
        Error is an entire 768-vector and moves along its zero-reference direction.
        stop fixes whole intermediate activations at clean values, for path checks.
        """
        from sfc_alti.sae_hooks import capture, attention_module, output_hook
        clean_stops = {l: capture(self.model, batch, l)[1] for l in stop}
        state = {}

        def edit(x):
            z = self.saes[source].encode(x)
            if feature is None:
                error = x - self.saes[source].decode(z)
                delta = torch.zeros_like(x)
                delta[:, position] = -fraction * error[:, position]
            else:
                dz = torch.zeros_like(z)
                dz[:, position, feature] = -fraction * z[:, position, feature]
                delta = self.saes[source].decoder(dz)
            return x + delta

        def record(x):
            z = self.saes[target].encode(x)
            state.update(features=z.detach(), error=(x-self.saes[target].decode(z)).detach())
            return x

        with ExitStack() as stack:
            stack.enter_context(output_hook(attention_module(self.model, source), edit))
            for l, clean in clean_stops.items():
                stack.enter_context(output_hook(attention_module(self.model, l), lambda x, c=clean: c))
            stack.enter_context(output_hook(attention_module(self.model, target), record))
            state['logits'] = self.model(**batch).logits.detach()
        return state
