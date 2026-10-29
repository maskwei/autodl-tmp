"""Compatibility for numeric scientific notation loaded as strings by PyYAML.

Normalize a local calculation-only copy. Preserve pinned configs, experiment
identity, SAE keys, checkpoint files and the intended numeric threshold.
"""
import functools
import inspect
import math

_INSTALLED=False
_REPORTED=set()

def numeric_config(config):
    value=config["activation_floor"]
    if isinstance(value,bool):
        raise ValueError("activation_floor must be a nonnegative finite number")
    number=float(value)
    if not math.isfinite(number) or number<0:
        raise ValueError("activation_floor must be a nonnegative finite number")
    if isinstance(value,str):
        key=value
        if key not in _REPORTED:
            print(f"CONFIG_COMPAT activation_floor: {value!r} -> {number} (numeric value preserved)",flush=True)
            _REPORTED.add(key)
        return dict(config,activation_floor=number)
    return config

def _wrap(function):
    signature=inspect.signature(function)
    @functools.wraps(function)
    def wrapped(*args,**kwargs):
        bound=signature.bind(*args,**kwargs)
        bound.arguments["config"]=numeric_config(bound.arguments["config"])
        return function(*bound.args,**bound.kwargs)
    return wrapped

def install():
    global _INSTALLED
    if _INSTALLED:return
    from sfc_alti import causal_feature_selection as selection
    from sfc_alti import compute_attributions as attribution
    for name in ("discover_features","validate_candidates","active_nodes"):
        setattr(selection,name,_wrap(getattr(selection,name)))
    attribution.compute_sample=_wrap(attribution.compute_sample)
    # compute_attributions imports active_nodes by name; normalize direct use too.
    attribution.active_nodes=selection.active_nodes
    _INSTALLED=True
