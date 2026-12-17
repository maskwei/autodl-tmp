"""Independent tests for Note 45 Fast SSP (pure CPU, no model, no GPU).

These tests validate the auditable arithmetic and protocol guards.  They are
designed to be runnable on the AutoDL server with `python -m pytest tests/test_ssp_fast.py`
on AutoDL only.

Coverage required by the task book (Section 7.2):
  - linear, interaction, dummy-player games
  - M = 0 / 1 / 2 edge cases
  - q(k) normalization and complement symmetry
  - complement-sampling counting (each unit = two evaluations)
  - residual endpoints vanish
  - recovery / restart stream consistency (seed independence from proxy)
  - prohibition of running the un-frozen full experiment
"""
from __future__ import annotations

import numpy as np
import pytest

from sfc_alti.ssp_fast.estimators import (
    size_distribution,
    permutation_orders,
    shapley_from_values,
    exact_shapley,
    residual_correction,
    subset_term,
    exact_subset_expectation,
    exact_m2,
    permutation_estimate,
    comparison_metrics,
)
from sfc_alti.ssp_fast.methods import (
    method as parse_method,
    m2,
    validate_methods,
    M0_REFERENCE,
    M2_PRIMARY,
)
from sfc_alti.ssp_fast.config import FastConfig, STAGES


# --------------------------------------------------------------------------
# q(k) distribution
# --------------------------------------------------------------------------
def test_size_distribution_normalized_and_symmetric():
    for m in (2, 3, 8, 12, 20):
        q = size_distribution(m)
        assert q.shape == (m - 1,)
        assert abs(q.sum() - 1.0) < 1e-12
        # q(k) == q(m-k) symmetry
        for k in range(1, m):
            assert abs(q[k - 1] - q[m - k - 1]) < 1e-12


def test_size_distribution_rejects_small_m():
    with pytest.raises(ValueError):
        size_distribution(1)


# --------------------------------------------------------------------------
# exact Shapley
# --------------------------------------------------------------------------
def test_exact_shapley_linear():
    m = 8
    scale = np.array([1.0 + 0.5 * i for i in range(m)])
    def v(idx):
        return sum(scale[i] for i in idx)
    phi, values = exact_shapley(v, m)
    # For an additive game the Shapley value equals the marginal contribution.
    assert np.allclose(phi, scale, atol=1e-12)
    assert np.allclose(phi.sum(), v(list(range(m))), atol=1e-12)


def test_exact_shapley_dummy_player():
    # v depends only on player 0; player 1 is a dummy.
    def v(idx):
        return 5.0 + (3.0 if 0 in idx else 0.0)
    phi, _ = exact_shapley(v, 2)
    assert abs(phi[1]) < 1e-12
    assert abs(phi[0] - 3.0) < 1e-12


def test_exact_shapley_interaction():
    m = 4
    def v(idx):
        s = set(idx)
        out = sum(1.0 * i for i in idx)
        if {0, 1} <= s:
            out += 4.0
        return out
    phi, _ = exact_shapley(v, m)
    # players 0 and 1 each carry half the interaction (+2), plus their main effect
    np.testing.assert_allclose(phi, [2.,3.,2.,3.], atol=1e-9)


def test_shapley_from_values_edge_m0_m1_m2():
    # M=1
    assert abs(shapley_from_values(np.array([1.0, 3.0]))[0] - 2.0) < 1e-12
    # M=2 additive
    phi2 = shapley_from_values(np.array([0.0, 2.0, 3.0, 5.0]))
    assert np.allclose(phi2, [2.0, 3.0], atol=1e-12)
    # M=0 (single value)
    assert shapley_from_values([7.]).shape == (0,)


# --------------------------------------------------------------------------
# residual correction
# --------------------------------------------------------------------------
def test_residual_endpoints_vanish():
    m = 6
    def v(idx):
        return sum(1.0 * i for i in idx) + 0.5 * len(idx) ** 2
    _, values = exact_shapley(v, m)
    c = np.array([1.0 * i for i in range(m)])
    r, b, e = residual_correction(values, c)
    assert abs(e[0]) < 1e-10
    assert abs(e[-1]) < 1e-10
    # b = r(N)/m
    assert abs(b - r[-1] / m) < 1e-12
    # e(S) = r(S) - |S| b
    for mask in range(len(values)):
        k = mask.bit_count()
        assert abs(e[mask] - (r[mask] - k * b)) < 1e-12


def test_exact_m2_perfect_linear_proxy_zero_residual():
    m = 8
    scale = np.array([1.0 + 0.5 * i for i in range(m)])
    def v(idx):
        return sum(scale[i] for i in idx)
    _, values = exact_shapley(v, m)
    c = scale.copy()
    m2_phi = exact_m2(values, c)
    true_phi, _ = exact_shapley(v, m)
    assert np.allclose(m2_phi, true_phi, atol=1e-9)


def test_exact_m2_m1_direct_difference():
    # M=1: exact_m2 returns v(N)-v(empty)
    vals = np.array([2.0, 5.0])
    c = np.array([0.0])
    assert abs(exact_m2(vals, c)[0] - 3.0) < 1e-12


def test_exact_subset_expectation_equals_residual_shapley():
    m = 6
    def v(idx):
        return sum(1.0 * i for i in idx) + (3.0 if 0 in idx and 1 in idx else 0.0)
    _, values = exact_shapley(v, m)
    c = np.array([1.0 * i for i in range(m)])
    _, b, _ = residual_correction(values, c)
    true_phi, _ = exact_shapley(v, m)
    resid = exact_subset_expectation(values, c)
    assert np.allclose(resid, true_phi - c - b, atol=1e-9)


# --------------------------------------------------------------------------
# permutation M0
# --------------------------------------------------------------------------
def test_permutation_orders_antithetic():
    m = 10
    orders = permutation_orders(m, 2, seed=42, antithetic=True)
    assert orders.shape == (2, m)
    # P=2 antithetic is one order and its reverse
    assert torch_equal_reverse(orders[0], orders[1])


def torch_equal_reverse(a, b):
    import torch
    return torch.equal(a, b.flip(0))


def test_permutation_estimate_conserves():
    m = 6
    def v(idx):
        return sum(1.0 * i for i in idx)
    phi, samples, orders = permutation_estimate(v, m, p=16, seed=0)
    assert np.isfinite(phi).all()
    # each permutation telescopes to v(N)-v(empty)
    assert np.allclose(samples.sum(1), v(list(range(m))), atol=1e-9)


# --------------------------------------------------------------------------
# methods registry
# --------------------------------------------------------------------------
def test_method_parse_all_variants():
    assert parse_method("M0_P32").permutations == 32
    assert parse_method("M0_P1").permutations == 1
    assert parse_method("M0_P2_ANTI").antithetic is True
    assert parse_method("M0_P4_ANTI").permutations == 4
    assert parse_method("M1_GRAD").proxy == "grad"
    assert parse_method("M1_IG4").proxy == "ig4"
    spec = parse_method("M2_B512_GRAD_COMP")
    assert spec.budget == 512 and spec.proxy == "grad" and spec.sampling == "complement"


def test_method_invalid_family():
    with pytest.raises(ValueError):
        parse_method("M3_X")


def test_m2_complement_requires_even_budget():
    with pytest.raises(ValueError):
        m2(513, "none", "complement")  # odd budget with complement


def test_validate_methods_unique():
    assert validate_methods(("M0_P32", "M1_GRAD")) == ("M0_P32", "M1_GRAD")
    with pytest.raises(ValueError):
        validate_methods(("M0_P32", "M0_P32"))


def test_default_methods_contain_all_families():
    from sfc_alti.ssp_fast.methods import DEFAULT_LOCAL_METHODS
    names = set(DEFAULT_LOCAL_METHODS)
    assert M0_REFERENCE in names
    assert {"M0_P1", "M0_P2", "M0_P4", "M0_P2_ANTI", "M0_P4_ANTI"} <= names
    assert {"M1_GRAD", "M1_IG4"} <= names
    assert set(M2_PRIMARY) <= names


# --------------------------------------------------------------------------
# config protocol guards
# --------------------------------------------------------------------------
def test_fast_config_fixes_d12_and_permutations():
    cfg = FastConfig()
    assert cfg.depth == 12
    assert cfg.top_permutations == 64 and cfg.input_permutations == 64
    with pytest.raises(ValueError):
        FastConfig(depth=10)
    with pytest.raises(ValueError):
        FastConfig(top_permutations=32)


def test_fast_config_stages():
    assert STAGES == ("preflight", "exact", "local", "pilot", "freeze", "test1000", "summary")


# --------------------------------------------------------------------------
# comparison metrics
# --------------------------------------------------------------------------
def test_comparison_metrics_perfect_match():
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    m = comparison_metrics(ref, ref)
    assert m["relative_l2"] < 1e-12
    assert m["cosine"] == pytest.approx(1.0)
    assert m["spearman"] == pytest.approx(1.0)
    assert m["top10_overlap"] == 1.0


# --------------------------------------------------------------------------
# gating: forbid un-frozen full run
# --------------------------------------------------------------------------
import torch
from types import SimpleNamespace
from sfc_alti.ssp_fast.sampling import grad_proxy, run_m2, masks
from sfc_alti.ssp_fast.stages import StageRunner, gated_test1000, store, checked
from sfc_alti.ssp_scalability.config import digest, save


def players(m=3):
    inc = torch.tensor([[2.,0.],[0.,1.],[1.,-1.]], dtype=torch.float64)[:m]
    pos = torch.tensor([1,0,1])[:m]
    ref = torch.zeros(2,2,dtype=torch.float64)
    return SimpleNamespace(num_players=m, positions=pos, h_orig=ref.index_add(0,pos,inc),
                           h_ref=ref, dtype=ref.dtype,device=ref.device,
                           gather_increments=lambda idx,out_dtype:inc[idx].to(out_dtype))


def linear(h):
    return 3*h[:,0,1]+4*h[:,1,0]+h[:,1,1]+8


@pytest.mark.parametrize("ig",[False,True])
def test_player_positions_and_midpoint(ig):
    bundle = SimpleNamespace(player_set=players())
    c = grad_proxy(bundle,None,linear,ig4=ig)
    np.testing.assert_allclose(c,[8,3,3])
    z = grad_proxy(bundle,None,lambda h: h[:,1,0].square(),ig4=ig)
    np.testing.assert_allclose(z,[6,0,3])


@pytest.mark.parametrize("m",[0,1,2,3])
@pytest.mark.parametrize("paired",[True,False])
def test_kernel(m,paired):
    ps = players(m)
    c = torch.tensor([8.,3.,3.],dtype=torch.float64)[:m]
    res = run_m2(ps,linear,proxy_c=c,budget=512,sampling="complement" if paired else "independent")
    torch.testing.assert_close(res.phi,c)
    assert res.physical_forward_states==(514 if m>=2 else 2)
    assert res.num_independent_units==((256 if paired else 512) if m>=2 else 0)
    assert res.max_residual_endpoint_error==0


def test_accurate_credit_sum():
    from sfc_alti.ssp_fast.sampling import credit_sum
    assert credit_sum(torch.tensor([1e18, 10.828433990478516, -1e18],
                                   dtype=torch.float64)) == 10.828433990478516


@pytest.mark.parametrize("paired", [True, False])
def test_extended_reduction_matches_same_coalitions(paired):
    from sfc_alti.ssp_fast.sampling import extended_reduction, size_distribution_tensor, projector
    ps = players()
    c = torch.tensor([1., 4., -2.], dtype=torch.float64)
    units = 128 if paired else 256
    blocks = list(masks(3, units, 17, paired, ps.device))
    project = projector(ps)
    outputs = [linear(project(mask)) for mask in blocks]
    phi, mean, bias, error, se = extended_reduction(
        c, 8., 22., size_distribution_tensor(3, ps.device), blocks, outputs, units, paired)
    result = run_m2(ps, linear, proxy_c=c, budget=256, seed=17,
                    sampling="complement" if paired else "independent")
    torch.testing.assert_close(phi, result.phi)
    torch.testing.assert_close(mean, result.residual_mean)
    assert bias == pytest.approx(result.bias_b)
    assert se == pytest.approx(result.mean_standard_error)
    assert error < 1e-12


def test_m2_endpoints_match_single_capture_and_keep_coalitions_batched():
    sizes = []
    def game(h):
        sizes.append(len(h))
        return linear(h) + (0.00113804 if len(h) == 2 else 0.)
    res = run_m2(players(), game, proxy_c=torch.zeros(3), budget=512, sampling="complement")
    assert sizes[:2] == [1, 1] and max(sizes[2:]) > 2
    assert (res.v_empty, res.v_full) == (8., 22.)
    assert res.num_sampled_coalitions == 512 and res.num_independent_units == 256


def test_m2_input_only_splits_endpoints():
    from sfc_alti.ssp_fast.pipeline import separate_input_endpoints
    x = {"input_ids":torch.tensor([[9,1,2,9]]), "attention_mask":torch.ones(1,4)}
    ref = {"input_ids":torch.tensor([[9,0,0,9]])}
    sizes = []
    def game(batch):
        sizes.append(len(batch["input_ids"]))
        return batch["input_ids"].sum(1)
    value = separate_input_endpoints(game, x, ref)
    assert value({"input_ids":torch.cat((ref["input_ids"], x["input_ids"]))}).tolist() == [18,21]
    assert value({"input_ids":torch.tensor([[9,1,0,9],[9,0,2,9]])}).tolist() == [19,20]
    assert sizes == [1,1,2]


def test_sampler_resume_and_oom():
    ps = players()
    def interaction(h):
        return linear(h)+h[:,0,1]*h[:,1,0]
    def limited(h):
        if len(h)>3:
            raise torch.cuda.OutOfMemoryError("synthetic retry")
        return interaction(h)
    args = dict(proxy_c=torch.zeros(3),seed=77,sampling="complement",budget=128)
    r = run_m2(ps,limited,batch_size=16,**args)
    other = run_m2(ps,interaction,batch_size=3,**args)
    assert r.oom_retry_count>0
    torch.testing.assert_close(r.phi,other.phi)
    block = torch.cat(list(masks(3,67,77,True,"cpu")))
    assert torch.equal(block[::2],~block[1::2])
    with pytest.raises(ValueError):
        run_m2(ps,linear,proxy_c=torch.zeros(3),budget=127,sampling="complement")


def test_disabled_and_bad_approval(tmp_path,monkeypatch):
    import sfc_alti.ssp_fast.config as config
    monkeypatch.setattr(config,"ROOT",tmp_path)
    cfg = FastConfig()
    for stage in STAGES:
        assert StageRunner(cfg).execute(stage)["status"]=="disabled"
    assert not cfg.out.exists()
    path = cfg.out/"freeze/manifest.json"
    for bad in (None,{},{"status":"review_pending"}):
        if bad is not None:
            save(path,bad)
        assert not gated_test1000(cfg,True,True)
    with pytest.raises(PermissionError):
        StageRunner(cfg,run=True,confirm_full=True).execute("test1000")


def test_approved_only_with_matching_inputs(tmp_path,monkeypatch):
    import sfc_alti.ssp_fast.config as config
    monkeypatch.setattr(config,"ROOT",tmp_path)
    cfg = FastConfig(max_relative_l2=1.,min_input_spearman=.6,max_comp_abs_delta=.1,max_suff_abs_delta=.1)
    key = digest({"model":"frozen"})
    save(cfg.out/"fingerprint.json",{"model":"frozen"})
    for split in ("validation","test"):
        save(cfg.out/f"{split}_panel.json",[split])
    method = "M0_P2_ANTI"
    evidence = dict(method=method,n=32,paired=4,l2=.5,rho=.7,comp=.05,suff=.07,forecast={"hours":2.})
    store(cfg.out/"freeze"/f"{method}.json",key,evidence)
    manifest = dict(method=method,status="approved",policy=cfg.policy(),settings=digest(cfg.as_dict()),
                    evidence=digest(evidence),validation=digest(["validation"]),test=digest(["test"]))
    store(cfg.out/"freeze/manifest.json",key,manifest)
    assert gated_test1000(cfg,True,True)
    assert not gated_test1000(cfg,True,False)
    assert not gated_test1000(cfg,False,True)
    save(cfg.out/"test_panel.json",["changed"])
    assert not gated_test1000(cfg,True,True)


def test_checkpoint_identity(tmp_path):
    path = tmp_path/"task.json"
    store(path,"a",{"x":1})
    assert checked(path,"a")=={"x":1}
    with pytest.raises(ValueError):
        checked(path,"b")
    with pytest.raises(ValueError):
        store(path,"a",{"x":2})


def test_notebook_code():
    import ast, json
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/"notebooks/bert_sst2_circuit/45_BERT_Fast_SSP_Test1000.ipynb"
    for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
        if cell["cell_type"]=="code":
            assert ast.parse("".join(cell["source"])).body


def test_real_schedule_and_resume(tmp_path,monkeypatch):
    import sfc_alti.ssp_fast.config as config
    monkeypatch.setattr(config,"ROOT",tmp_path)
    runner = StageRunner(FastConfig(),run=True)
    rows = [dict(original_index=i) for i in range(32)]
    jobs = list(runner._schedule(rows,"M0_P2_ANTI",True))
    assert len(jobs)==32+6+12+28
    assert len(set(t[-1] for t in jobs))==len(jobs)
    formal = list(runner._schedule(rows,"M0_P2_ANTI",False))
    assert len(formal)==64 and all(t[1]!="M0_P32" for t in formal)
    runner.key, runner.stage, runner.deadline = "key","pilot",float("inf")
    runner.new = runner.reused = 0
    assert runner._job("one",lambda:{"ok":1})=={"ok":1}
    assert runner._job("one",lambda:pytest.fail("recomputed"))=={"ok":1}
    assert (runner.new, runner.reused)==(1,1)


def test_d12_credit_chain(monkeypatch):
    from sfc_alti.ssp_fast import pipeline
    monkeypatch.setattr(pipeline,"sync_time",lambda:0.)
    monkeypatch.setattr(pipeline,"build_ssp2_player_bundle",lambda rep,l,top,*a,**kw:(l,top))
    monkeypatch.setattr(pipeline,"scalarizer",lambda bundle,phi,sae:bundle[0])
    monkeypatch.setattr(pipeline,"make_value_fn",lambda model,l,mask,cap,down,top:down)
    def fake(bundle,down,name,seed,batch,expected,top):
        l,cls = bundle
        assert top==cls==(l==11)
        assert down==(None if top else l+1)
        assert expected==((-1.,1.) if top else (0.,2.))
        return torch.tensor([2.]),{}
    monkeypatch.setattr(pipeline,"estimate",fake)
    cap = SimpleNamespace(delta_margin=2.,original_margin=1.,reference_margin=-1.,
                          h_orig=range(12),h_ref=range(12))
    a = SimpleNamespace(saes=range(12),model=None)
    bundle,phi,logs = pipeline.propagate(a,cap,None,8,"M0_P2_ANTI",0,128)
    assert [x["layer"] for x in logs]==list(reversed(range(12)))
    assert bundle==(0,False) and phi.item()==2.
