import pytest

torch = pytest.importorskip("torch")

from halo_sport import join_adapters as ja  # noqa: E402


def _adapter(r: int, alpha: int, seed: int, mods=("m.q", "m.v")):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for m in mods:
        sd[m + ja.A] = torch.randn(r, 6, generator=g)
        sd[m + ja.B] = torch.randn(5, r, generator=g)
    return sd, {"r": r, "lora_alpha": alpha, "target_modules": ["q", "v"]}


def test_join_is_exact_sum_of_deltas():
    sd1, c1 = _adapter(4, 8, 0)
    sd2, c2 = _adapter(2, 16, 1)
    sd, cfg = ja.join_state(sd1, c1, sd2, c2)
    assert cfg["r"] == 6 and cfg["lora_alpha"] == 6 and cfg["target_modules"] == ["q", "v"]
    for m in ("m.q", "m.v"):
        want = ja.delta(sd1, c1, m) + ja.delta(sd2, c2, m)
        assert torch.allclose(ja.delta(sd, cfg, m), want, atol=1e-5)


def test_join_refuses_mismatched_modules_and_patterns():
    sd1, c1 = _adapter(4, 8, 0)
    sd2, c2 = _adapter(4, 8, 1, mods=("m.q",))
    with pytest.raises(ValueError):
        ja.join_state(sd1, c1, sd2, c2)
    with pytest.raises(ValueError):
        ja.join_state(sd1, c1 | {"rank_pattern": {"m.q": 8}}, sd1, c1)
    with pytest.raises(ValueError):
        ja.join_state(sd1, c1 | {"use_dora": True}, sd1, c1)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
