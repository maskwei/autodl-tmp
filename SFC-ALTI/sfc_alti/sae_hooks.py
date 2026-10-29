from contextlib import contextmanager
import torch

def attention_module(model, layer):
    if model.config.model_type != "bert":
        raise ValueError("Only BERT hook semantics have been verified")
    return model.bert.encoder.layer[layer].attention.output.LayerNorm

@contextmanager
def output_hook(module, function):
    handle = module.register_forward_hook(lambda mod, inputs, output: function(output))
    try:
        yield
    finally:
        handle.remove()

def capture(model, batch, layer):
    result = {}
    def save(output):
        result["activation"] = output.detach()
        return output
    with torch.no_grad(), output_hook(attention_module(model, layer), save):
        logits = model(**batch).logits.detach()
    return logits, result["activation"]

def assert_frozen(model):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise AssertionError("Classifier must remain frozen in eval mode")

def margin(logits, targets):
    if logits.shape[-1] != 2:
        raise ValueError("Only binary classification margin is implemented")
    targets = targets.reshape(-1)
    return logits.gather(-1, targets[:, None]).squeeze(-1) - logits.gather(-1, (1-targets)[:, None]).squeeze(-1)
