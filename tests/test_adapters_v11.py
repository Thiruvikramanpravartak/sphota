import numpy as np
import pytest

from sphota.adapters import Adapter, AdapterError, _set_name, load_adapter


def _gelu_tanh(z):
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))


def test_mlp2_roundtrip_and_forward(tmp_path):
    rng = np.random.default_rng(0)
    d, h, D = 8, 16, 4
    ad = Adapter(
        "toy/model",
        rng.normal(size=(d, D)).astype(np.float32),
        rng.normal(size=D).astype(np.float32),
        {"kind": "mlp2"},
        W1=rng.normal(size=(d, h)).astype(np.float16),
        c1=rng.normal(size=h).astype(np.float16),
        W2=rng.normal(size=(h, D)).astype(np.float16),
        c2=rng.normal(size=D).astype(np.float32),
    )
    p = ad.save(tmp_path / "toy.npz")
    back = load_adapter(p)
    assert back.W1 is not None and back.W1.dtype == np.float32
    x = rng.normal(size=(3, d)).astype(np.float32)
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    want = (
        xn @ ad.A
        + ad.b
        + _gelu_tanh(xn @ ad.W1.astype(np.float32) + ad.c1.astype(np.float32))
        @ ad.W2.astype(np.float32)
        + ad.c2
    )
    np.testing.assert_allclose(back(x), want, rtol=1e-4, atol=1e-4)


def test_linear_adapter_unchanged_without_hidden_layer():
    A = np.eye(3, dtype=np.float32)
    ad = Adapter("toy", A, np.zeros(3, np.float32))
    x = np.array([[3.0, 4.0, 0.0]], np.float32)
    np.testing.assert_allclose(ad(x), [[0.6, 0.8, 0.0]], atol=1e-6)


def test_adapter_set_selection(monkeypatch):
    monkeypatch.delenv("SPHOTA_ADAPTERS", raising=False)
    assert _set_name(None) == "v1.3"
    assert _set_name("v1") == "v1"
    monkeypatch.setenv("SPHOTA_ADAPTERS", "v1")
    assert _set_name(None) == "v1"
    with pytest.raises(AdapterError, match="unknown adapter set"):
        _set_name("v9")


@pytest.mark.parametrize("name", ["v1.2", "v1.3"])
def test_mlp_registry_verifies_and_runs(name):
    """Every shipped v1.2 / v1.3 adapter is checksum-verified, records its set and maps into s1."""
    from sphota.adapters import get_adapter, registry

    reg = registry(adapters=name)
    assert reg["set"] == name and len(reg["adapters"]) == 7
    rng = np.random.default_rng(0)
    for model, entry in reg["adapters"].items():
        ad = get_adapter(model, name)
        assert ad.meta["set"] == name and entry["kind"] == "mlp2"
        y = ad(rng.normal(size=(2, ad.in_dim)).astype(np.float32))
        assert y.shape == (2, 256) and np.isfinite(y).all()


def _toy_arrays(d=8, D=4):
    rng = np.random.default_rng(1)
    return {
        "A": rng.normal(size=(d, D)).astype(np.float32),
        "b": np.zeros(D, np.float32),
        "meta": np.array('{"model": "toy/model"}'),
    }


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda a: a.update(evil=np.zeros(3, np.float32)), "not an adapter file"),
        (lambda a: a.pop("b"), "not an adapter file"),
        (lambda a: a.update(b=np.zeros(5, np.float32)), "A must be"),
        (lambda a: a.update(A=np.full((8, 4), np.nan, np.float32)), "finite"),
        (lambda a: a.update(A=np.zeros((8, 4), np.int64)), "finite floating-point"),
        (lambda a: a.update(W1=np.zeros((8, 16), np.float32)), "must come together"),
        (lambda a: a.update(meta=np.array('["not", "an", "object"]')), "meta must be"),
        (lambda a: a.update(meta=np.array("{not json")), "not a valid adapter file"),
    ],
)
def test_hostile_adapter_files_are_refused(tmp_path, mutate, match):
    arrays = _toy_arrays()
    mutate(arrays)
    p = tmp_path / "x.npz"
    np.savez(p, **arrays)
    with pytest.raises(AdapterError, match=match):
        load_adapter(p)


def test_adapter_size_limit_and_garbage(tmp_path, monkeypatch):
    p = tmp_path / "big.npz"
    np.savez(p, **_toy_arrays(), A2=np.zeros((4, 4), np.float32), b2=np.zeros(4, np.float32))
    assert load_adapter(p).A2 is not None  # a valid optional layer loads
    monkeypatch.setenv("SPHOTA_MAX_ADAPTER_MB", "0.0001")
    with pytest.raises(AdapterError, match="over the"):
        load_adapter(p)
    monkeypatch.delenv("SPHOTA_MAX_ADAPTER_MB")
    g = tmp_path / "garbage.npz"
    g.write_bytes(b"this is not a zip archive")
    with pytest.raises(AdapterError, match="not a readable"):
        load_adapter(g)
