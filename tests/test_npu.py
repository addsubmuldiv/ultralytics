# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import pytest
import torch

from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.nn.modules.block import RealNVP
from ultralytics.utils.checks import check_amp
from ultralytics.utils.nms import TorchNMS
from ultralytics.utils.torch_utils import select_device


def npu_is_available():
    """Return whether torch_npu is importable and at least one Ascend NPU is visible."""
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def npu_device_count():
    """Return visible Ascend NPU device count, or 0 when torch_npu is unavailable."""
    return torch.npu.device_count() if npu_is_available() else 0


def test_realnvp_prior_log_prob_matches_multivariate_normal_cpu():
    """Test RealNVP analytic prior log-prob matches PyTorch distribution semantics on CPU."""
    flow = RealNVP()
    z = torch.tensor([[0.0, 0.0], [1.0, -2.0], [3.0, 4.0]], requires_grad=True)

    actual = flow.prior_log_prob(z)
    expected = flow.prior.log_prob(z)
    assert torch.allclose(actual, expected)

    actual.sum().backward()
    actual_grad = z.grad.clone()
    z.grad = None
    expected.sum().backward()
    assert torch.allclose(actual_grad, z.grad)


def test_realnvp_log_prob_matches_distribution_reference_cpu():
    """Test full RealNVP log-prob and gradients match the previous distribution-based reference."""
    flow = RealNVP()
    x = torch.tensor([[0.2, -0.4], [1.0, -2.0], [-1.5, 0.7]], requires_grad=True)

    actual = flow.log_prob(x)
    z, log_det = flow.backward_p(x)
    expected = torch.distributions.MultivariateNormal(flow.loc, flow.cov).log_prob(z) + log_det
    assert torch.allclose(actual, expected)

    actual.sum().backward()
    actual_x_grad = x.grad.clone()
    actual_param_grad = flow.s[0][0].weight.grad.clone()

    flow.zero_grad(set_to_none=True)
    x.grad = None
    expected.sum().backward()

    assert torch.allclose(actual_x_grad, x.grad)
    assert torch.allclose(actual_param_grad, flow.s[0][0].weight.grad)


@pytest.mark.skipif(not npu_is_available(), reason="Ascend NPU is not available")
def test_npu_trainer_memory_helpers():
    """Test trainer memory helpers use torch.npu APIs on Ascend NPU devices."""
    torch.npu.set_device(0)
    trainer = BaseTrainer.__new__(BaseTrainer)
    trainer.device = torch.device("npu:0")

    assert trainer._get_memory() >= 0
    assert 0 <= trainer._get_memory(fraction=True) <= 1
    trainer._clear_memory(1.0)


@pytest.mark.skipif(not npu_is_available(), reason="Ascend NPU is not available")
def test_npu_check_amp_does_not_probe_cuda(monkeypatch):
    """Test AMP checks on NPU do not call CUDA device-property APIs."""

    def cuda_probe(*args, **kwargs):
        raise AssertionError("CUDA device properties should not be queried for NPU AMP checks")

    torch.npu.set_device(0)
    monkeypatch.setattr(torch.cuda, "get_device_name", cuda_probe)
    model = YOLO("yolo26n.yaml").model.to("npu:0")

    assert check_amp(model)


@pytest.mark.skipif(npu_device_count() < 2, reason="At least two Ascend NPUs are required")
def test_select_device_accepts_multi_npu(monkeypatch):
    """Test multi-NPU device strings map LOCAL_RANK to the matching Ascend device."""
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert select_device("npu:0,npu:1", verbose=False) == torch.device("npu:0")

    monkeypatch.setenv("LOCAL_RANK", "1")
    assert select_device("npu:0,npu:1", verbose=False) == torch.device("npu:1")


@pytest.mark.skipif(not npu_is_available(), reason="Ascend NPU is not available")
def test_npu_setup_ddp_uses_hccl(monkeypatch):
    """Test NPU DDP setup selects HCCL and does not call CUDA device setup."""
    calls = {}
    trainer = BaseTrainer.__new__(BaseTrainer)
    trainer.device = torch.device("npu:0")
    trainer.world_size = 2

    monkeypatch.setattr("ultralytics.engine.trainer.RANK", 0)
    monkeypatch.setattr("ultralytics.engine.trainer.LOCAL_RANK", 0)
    monkeypatch.setattr(torch.npu, "set_device", lambda index: calls.setdefault("npu_device", index))
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: (_ for _ in ()).throw(AssertionError(index)))
    monkeypatch.setattr("ultralytics.engine.trainer.dist.is_hccl_available", lambda: True)

    def init_process_group(**kwargs):
        calls["init_process_group"] = kwargs

    monkeypatch.setattr("ultralytics.engine.trainer.dist.init_process_group", init_process_group)

    trainer._setup_ddp()

    assert calls["npu_device"] == 0
    assert calls["init_process_group"]["backend"] == "hccl"
    assert calls["init_process_group"]["rank"] == 0
    assert calls["init_process_group"]["world_size"] == 2


@pytest.mark.skipif(not npu_is_available(), reason="Ascend NPU is not available")
def test_npu_nms_matches_torch_nms():
    """Test NPU-native NMS returns the same kept indices as the torch implementation."""
    torch.npu.set_device(0)
    generator = torch.Generator().manual_seed(0)
    boxes = torch.rand(96, 4, generator=generator)
    boxes[:, 2:] = boxes[:, :2] + torch.rand(96, 2, generator=generator).mul(0.25).add(0.01)
    boxes *= 640
    scores = torch.rand(96, generator=generator)

    for iou_threshold in (0.3, 0.5, 0.7):
        expected = TorchNMS.nms(boxes, scores, iou_threshold)
        actual = TorchNMS.npu_nms(boxes.to("npu:0"), scores.to("npu:0"), iou_threshold).cpu()

        assert torch.equal(actual, expected)


@pytest.mark.skipif(not npu_is_available(), reason="Ascend NPU is not available")
def test_npu_non_max_suppression_matches_cpu(monkeypatch):
    """Test full NMS postprocess output on NPU matches the CPU reference path."""
    import torchvision

    from ultralytics.utils.nms import non_max_suppression

    torch.npu.set_device(0)
    generator = torch.Generator().manual_seed(1)
    nc, extra, nboxes = 3, 51, 128
    prediction = torch.zeros(1, 4 + nc + extra, nboxes)
    centers = torch.rand(2, nboxes, generator=generator).mul(0.8).add(0.1)
    sizes = torch.rand(2, nboxes, generator=generator).mul(0.2).add(0.02)
    prediction[0, :4] = torch.cat((centers, sizes), dim=0) * 640
    prediction[0, 4 : 4 + nc] = torch.rand(nc, nboxes, generator=generator)
    prediction[0, 4 + nc :] = torch.rand(extra, nboxes, generator=generator)

    expected = non_max_suppression(prediction.clone(), conf_thres=0.2, iou_thres=0.55, nc=nc, max_time_img=30)[0]

    def cuda_or_cpu_nms_should_not_run(*args, **kwargs):
        raise AssertionError("NPU tensors should bypass torchvision.ops.nms")

    monkeypatch.setattr(torchvision.ops, "nms", cuda_or_cpu_nms_should_not_run)
    actual = non_max_suppression(
        prediction.to("npu:0"), conf_thres=0.2, iou_thres=0.55, nc=nc, max_time_img=30
    )[0].cpu()

    assert actual.shape == expected.shape
    assert torch.allclose(actual[:, :5], expected[:, :5], atol=1e-3, rtol=1e-3)
    assert torch.equal(actual[:, 5].to(torch.long), expected[:, 5].to(torch.long))
    assert torch.allclose(actual[:, 6:], expected[:, 6:], atol=1e-6, rtol=0)


@pytest.mark.skipif(not npu_is_available(), reason="Ascend NPU is not available")
def test_realnvp_prior_log_prob_stays_on_npu(monkeypatch):
    """Test RealNVP prior log-prob does not call MultivariateNormal on NPU."""
    torch.npu.set_device(0)
    flow = RealNVP().to("npu:0")
    z = torch.tensor([[0.0, 0.0], [1.0, -2.0], [3.0, 4.0]], device="npu:0", requires_grad=True)

    def fail_distribution(*args, **kwargs):
        raise AssertionError("RealNVP NPU prior log-prob should not call MultivariateNormal")

    monkeypatch.setattr(torch.distributions, "MultivariateNormal", fail_distribution)

    actual = flow.prior_log_prob(z)
    expected = -0.5 * z.square().sum(dim=-1) - z.new_tensor(2.0 * torch.pi).log()

    assert torch.allclose(actual, expected)
    actual.sum().backward()
    assert torch.allclose(z.grad, -z.detach())
