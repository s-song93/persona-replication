import pytest

from .test_runconfig import _load_script

torch = pytest.importorskip("torch")


def test_reports_missing_gpu(monkeypatch, capsys):
    pre = _load_script("gpu_preflight")
    monkeypatch.setenv("SLURMD_NODENAME", "node7")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert pre.main() == 1
    out = capsys.readouterr().out
    assert "FAILED on node node7" in out and "no usable GPU" in out and "--sbatch-arg=--exclude=node7" in out


@pytest.mark.parametrize("fault", [None, "ecc", "wrong"])
def test_detects_broken_second_gpu(monkeypatch, capsys, fault):
    pre = _load_script("gpu_preflight")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (9e10, 1e11))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "Fake GPU")
    ones = torch.ones

    def fake_ones(*shape, device=None):
        if device == "cuda:1" and fault == "ecc":
            raise RuntimeError("CUDA error: uncorrectable ECC error encountered\nsecond line")
        x = ones(*shape)
        return x * 2 if device == "cuda:1" and fault == "wrong" else x

    monkeypatch.setattr(torch, "ones", fake_ones)
    assert pre.main() == (1 if fault else 0)
    out = capsys.readouterr().out
    if fault == "ecc":
        assert "GPU 1: CUDA error: uncorrectable ECC error encountered\n" in out and "second line" not in out
    elif fault == "wrong":
        assert "GPU 1 returned a wrong result" in out
    else:
        assert "gpu preflight ok" in out
