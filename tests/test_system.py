"""Unit and smoke tests for LibreYOLO26 models, configs, losses, and export."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_SRC = REPO_ROOT / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from ly26.config import BOOL_FLAGS, KNOWN_KEYS, VALUE_FLAGS, config_to_cli_args, load_config, write_manifest


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PKG_SRC}{os.pathsep}{existing}" if existing else str(PKG_SRC)
    return env


def test_config_inheritance_and_overrides(tmp_path: Path):
    cfg = load_config(
        REPO_ROOT / "configs/det/m.yaml",
        overrides=["epochs=80", "lr_backbone_mult=0.20", "channels_last=false"],
    )
    assert cfg["run_name"] == "LibreYOLO26m"
    assert cfg["size"] == "m"
    assert cfg["backbone"] == "hgnetv2_b2.ssld_stage2_ft_in1k"
    assert cfg["epochs"] == 80
    assert cfg["lr_backbone_mult"] == pytest.approx(0.20)
    assert cfg["channels_last"] is False
    argv = config_to_cli_args(cfg)
    assert "--channels-last" not in argv
    assert "--signed-ltrb" in argv
    assert "--map-o365-head" in argv

    manifest = write_manifest(tmp_path / "out", {"run_name": "demo", "epochs": 10})
    assert manifest.exists()


def test_config_rejects_unknown_key(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("run_name: test\ntypo_flag: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(bad)


def test_config_boolean_flags_validate_values(tmp_path: Path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("run_name: test\nnesterov: \"false\"\n", encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg["nesterov"] is False
    assert "--nesterov" not in config_to_cli_args(cfg)

    cfg_path.write_text("run_name: test\nnesterov: \"true\"\n", encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg["nesterov"] is True
    assert "--nesterov" in config_to_cli_args(cfg)

    cfg_path.write_text("run_name: test\nnesterov: \"maybe\"\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nesterov"):
        load_config(cfg_path)

    with pytest.raises(ValueError, match="nesterov"):
        config_to_cli_args({"run_name": "test", "nesterov": "maybe"})


def test_sgd_optimizer_param_groups(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import build_optimizer, parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "core.py",
            "--optimizer", "sgd",
            "--lr", "0.01",
            "--lr-backbone-mult", "0.25",
            "--momentum", "0.937",
            "--nesterov",
            "--weight-decay", "0.0005",
        ],
    )
    args = parse_args()
    model = torch.nn.ModuleDict({"backbone": torch.nn.Linear(2, 2), "head": torch.nn.Linear(2, 1)})
    opt = build_optimizer(
        model, args.lr, args.lr_backbone_mult, args.weight_decay,
        optimizer=args.optimizer, momentum=args.momentum, nesterov=args.nesterov,
    )
    assert isinstance(opt, torch.optim.SGD)
    original = model["backbone"].weight.detach().clone()
    for group in opt.param_groups:
        assert group["lr"] == pytest.approx(0.0025 if group["is_backbone"] else 0.01)
        assert group["momentum"] == 0.937 and group["nesterov"]
        for param in group["params"]:
            assert group["weight_decay"] == (0.0 if param.ndim == 1 else 0.0005)
            param.grad = torch.ones_like(param)
    opt.step()
    assert not torch.equal(original, model["backbone"].weight)


def test_csp_fusion_and_distill_direct():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import (
        CleanExportWrapper,
        DetectionDistillLoss,
        DetectionLoss,
        LibreYOLO26,
    )

    torch.manual_seed(0)
    teacher = LibreYOLO26(
        size="m", num_classes=80, pretrained=False,
        backbone_override="hgnetv2_b2.ssld_stage2_ft_in1k",
        p2_fusion=False, neck_type="csp", neck_act="silu",
        neck_depth=2, neck_channels=(192, 256, 320), head_type="dw_cls",
        p5_context="peg_bn_attn", pan_p5_context="peg_bn_attn",
        sppf_shortcut=True, neck_down="scdown", signed_ltrb=True,
    ).eval()
    img = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        b_ref, s_ref = teacher(img)
    wrapper = CleanExportWrapper(teacher, imgsz=256, include_norm=True).eval()
    with torch.no_grad():
        b_exp, s_exp = wrapper(img)
    assert (b_ref - b_exp).abs().max().item() < 5e-4
    assert (s_ref - s_exp).abs().max().item() < 1e-5

    student = LibreYOLO26(
        size="n", num_classes=80, pretrained=False,
        backbone_override="hgnetv2_b0.ssld_stage2_ft_in1k",
        p2_fusion=False, neck_type="csp", neck_act="silu",
        neck_depth=1, neck_channels=(64, 128, 192), head_type="dw_cls",
        signed_ltrb=True,
    ).train()
    crit = DetectionLoss(num_classes=80, signed_ltrb=True)
    kd = DetectionDistillLoss(student_signed_ltrb=True, teacher_signed_ltrb=True)
    preds = student(img)
    gt_boxes = torch.tensor([[[20.0, 20.0, 120.0, 120.0]]])
    gt_labels = torch.tensor([[[3]]])
    gt_mask = torch.tensor([[[True]]])
    loss, _ = crit(preds, gt_boxes, gt_labels, gt_mask)
    with torch.no_grad():
        t_preds = teacher.forward_raw(img)
    kd_loss = kd(preds, t_preds)
    total = loss + 0.5 * kd_loss
    assert torch.isfinite(total)
    total.backward()


def test_all_released_configs_and_ly26_modules_compile():
    import py_compile

    for py_file in (PKG_SRC / "ly26").rglob("*.py"):
        py_compile.compile(str(py_file), doraise=True)

    core_src = (PKG_SRC / "ly26/core.py").read_text(encoding="utf-8")
    assert KNOWN_KEYS == set(BOOL_FLAGS) | set(VALUE_FLAGS)

    # Every non-cls YAML config must load and emit valid ly26.core CLI flags
    for yaml_path in sorted((REPO_ROOT / "configs").rglob("*.yaml")):
        if "cls" in yaml_path.parts:
            continue
        cfg = load_config(yaml_path)
        argv = config_to_cli_args(cfg)
        for tok in argv:
            if tok.startswith("--"):
                assert f'"{tok}"' in core_src, f"Flag {tok} from {yaml_path} missing from ly26/core.py"


def test_annealed_lab_bias_and_parse_hf_uri():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import (
        AnnealedLABBias,
        CleanExportWrapper,
        DetectionDistillLoss,
        LibreYOLO26,
        ModelEMA,
        parse_hf_uri,
    )

    assert parse_hf_uri("hf://org/repo/run/best.pt") == ("org/repo", "run/best.pt")
    with pytest.raises(ValueError):
        parse_hf_uri("hf://only-owner")

    m = LibreYOLO26(
        size="m", num_classes=80, pretrained=False,
        backbone_override="hgnetv2_b3.ssld_stage2_ft_in1k",
        p2_fusion=True, head_type="dense", strip_lab=True, lab_anneal_epochs=10,
    ).eval()
    annealed = [mod for mod in m.modules() if isinstance(mod, AnnealedLABBias)]
    assert len(annealed) > 0
    for mod in annealed:
        mod.bias.fill_(0.25)
    m.set_lab_anneal_alpha(1.0)
    ema = ModelEMA(m, decay=0.9998, tau=2000.0)
    m.set_lab_anneal_alpha(0.0)
    ema.update(m)
    for mod in ema.ema.modules():
        if isinstance(mod, AnnealedLABBias):
            assert float(mod.alpha.item()) == 0.0

    img = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        b_ref, s_ref = ema.ema(img)
    wrapper = CleanExportWrapper(ema.ema, imgsz=256, include_norm=True).eval()
    assert not any(isinstance(mod, AnnealedLABBias) for mod in wrapper.model.modules())
    with torch.no_grad():
        b_exp, s_exp = wrapper(img)
    assert (b_ref - b_exp).abs().max().item() < 5e-4
    assert (s_ref - s_exp).abs().max().item() < 1e-5

    kd = DetectionDistillLoss()
    raw_out = m.forward_raw(img)
    loss = kd(raw_out, raw_out)
    assert torch.isfinite(loss)
    assert kd.last_kd_cls is not None and torch.isfinite(kd.last_kd_cls)
    assert kd.last_kd_box is not None and torch.isfinite(kd.last_kd_box)


def test_freeze_backbone_permanent_partial_and_legacy_resume(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import LibreYOLO26, build_optimizer, set_lr_scale

    m = LibreYOLO26(size="n", num_classes=4, pretrained=False, freeze_stem=False)
    m.backbone.backbone_frozen = True
    m.train()
    assert not m.backbone.net.training
    assert m.neck.training and m.head.training
    m.backbone.backbone_frozen = False
    m.train()
    assert m.backbone.net.training

    opt = build_optimizer(m, lr=1e-3, lr_backbone_mult=0.05, weight_decay=0.05, fused=False)
    base_lrs = [g["lr"] for g in opt.param_groups]
    is_bb_group = [bool(g.get("is_backbone", False)) for g in opt.param_groups]
    assert sum(is_bb_group) == 2 and len(is_bb_group) == 6

    legacy_sd = opt.state_dict()
    for g in legacy_sd["param_groups"]:
        g.pop("is_backbone", None)
    opt.load_state_dict(legacy_sd)
    set_lr_scale(opt, base_lrs, 0.5, is_backbone_group=is_bb_group, backbone_scale=0.0)
    for g, is_bb in zip(opt.param_groups, is_bb_group):
        assert g["lr"] == (0.0 if is_bb else pytest.approx(5e-4))
    set_lr_scale(opt, base_lrs, 1.0, is_backbone_group=is_bb_group, backbone_scale=0.5)
    for g, is_bb in zip(opt.param_groups, is_bb_group):
        assert g["lr"] == (pytest.approx(2.5e-5) if is_bb else pytest.approx(1e-3))

    bb_init_path = tmp_path / "bb_init.pt"
    init_sd = {f"backbone.net.{k}": v.detach().clone() for k, v in m.backbone.net.state_dict().items()}
    torch.save({"model": init_sd}, bb_init_path)

    out_perm = tmp_path / "perm_freeze"
    res_perm = subprocess.run(
        [
            sys.executable, "-m", "ly26.core",
            "--size", "n", "--dataset", "synthetic", "--device", "cpu",
            "--imgsz", "128", "--synthetic-train", "8", "--synthetic-val", "4",
            "--epochs", "2", "--batch", "4", "--grad-accum", "2", "--workers", "0",
            "--no-freeze-stem", "--no-input-norm", "--backbone-ckpt", str(bb_init_path),
            "--freeze-backbone-epochs", "2", "--lr-backbone-mult", "0.0",
            "--eval-interval", "1", "--precise-bn", "4", "--close-mosaic", "0",
            "--output-dir", str(out_perm), "--run-name", "perm_freeze",
        ],
        env=_subprocess_env(), capture_output=True, text=True, timeout=120,
    )
    assert res_perm.returncode == 0, res_perm.stdout + "\n" + res_perm.stderr
    assert "Permanently freezing entire backbone" in res_perm.stdout
    assert "bb=FROZEN" in res_perm.stdout

    ckpt_perm = torch.load(out_perm / "last.pt", map_location="cpu", weights_only=True)
    assert len(ckpt_perm["optimizer"]["param_groups"]) == 4
    for sd_name in ("model", "ema_model"):
        for k, v0 in init_sd.items():
            v1 = ckpt_perm[sd_name][k]
            assert torch.equal(v0, v1), f"Permanent freeze mutated {sd_name}[{k}]!"

    out_part = tmp_path / "part_freeze"
    res_part = subprocess.run(
        [
            sys.executable, "-m", "ly26.core",
            "--size", "n", "--dataset", "synthetic", "--device", "cpu",
            "--imgsz", "128", "--synthetic-train", "8", "--synthetic-val", "4",
            "--epochs", "2", "--batch", "4", "--grad-accum", "2", "--workers", "0",
            "--no-freeze-stem", "--no-input-norm", "--backbone-ckpt", str(bb_init_path),
            "--freeze-backbone-epochs", "1", "--lr-backbone-mult", "0.05",
            "--eval-interval", "1", "--precise-bn", "0", "--close-mosaic", "0",
            "--output-dir", str(out_part), "--run-name", "part_freeze",
        ],
        env=_subprocess_env(), capture_output=True, text=True, timeout=120,
    )
    assert res_part.returncode == 0, res_part.stdout + "\n" + res_part.stderr
    assert "bb=FROZEN" in res_part.stdout
    assert "Epoch 2: unfreezing backbone" in res_part.stdout
    assert "bb_lr=" in res_part.stdout

    ckpt_part = torch.load(out_part / "last.pt", map_location="cpu", weights_only=True)
    assert len(ckpt_part["optimizer"]["param_groups"]) == 6
    assert ckpt_part["freeze_backbone_epochs"] == 1
    changed_conv = any(
        not torch.equal(v0, ckpt_part["model"][k])
        for k, v0 in init_sd.items()
        if v0.ndim == 4 and k.endswith(".weight")
    )
    assert changed_conv, "Partial freeze failed to update backbone 4D conv weights after unfreezing at epoch 2!"


def test_seg_config_loads_cleanly():
    cfg = load_config(REPO_ROOT / "configs/seg/m.yaml")
    assert cfg["task"] == "seg"
    assert cfg["num_masks"] == 64
    assert cfg["proto_fusion"] == "v3_edge"
    assert cfg["mask_ch"] == 96
    assert cfg["soft_masks"] is True
    assert cfg["seg_dice_weight"] == 0.5
    argv = config_to_cli_args(cfg)
    assert "--task" in argv and argv[argv.index("--task") + 1] == "seg"
    assert "--proto-fusion" in argv and argv[argv.index("--proto-fusion") + 1] == "v3_edge"
    assert "--mask-ch" in argv and argv[argv.index("--mask-ch") + 1] == "96"
    assert "--seg-dice-weight" in argv
    assert "--soft-masks" in argv


def test_seg_v3_edge_and_e2e_smoke(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import (
        CleanExportWrapper,
        LibreYOLO26,
        SegmentationLoss,
        SyntheticDetDataset,
        collate_det_batch,
        gpu_prepare_batch,
    )

    det_m = LibreYOLO26(size="n", num_classes=5, pretrained=False, head_type="dense", p2_fusion=True, task="det")
    det_ckpt = tmp_path / "det_init.pt"
    torch.save({"model": det_m.state_dict(), "ema_model": det_m.state_dict()}, det_ckpt)

    seg_m = LibreYOLO26(size="n", num_classes=5, pretrained=False, head_type="dense", p2_fusion=True, task="seg", num_masks=32)
    x = torch.rand(2, 3, 128, 128)
    seg_m.train()
    box_o, cls_o, mc_o, protos = seg_m(x)
    assert len(mc_o) == 3 and protos.shape == (2, 32, 32, 32)

    ds = SyntheticDetDataset(num_samples=4, imgsz=128, seed=7, augment=True, return_masks=True)
    batch = collate_det_batch([ds[i] for i in range(2)])
    imgs, gt_boxes, gt_labels, gt_mask, gt_masks, _ = batch
    imgs, gt_boxes, gt_labels, gt_mask, gt_masks = gpu_prepare_batch(
        imgs, gt_boxes, gt_labels, gt_mask, torch.device("cpu"), 128, augment=True, gt_masks=gt_masks
    )
    crit = SegmentationLoss(num_classes=5, strides=seg_m.head.strides)
    loss, parts = crit(seg_m(imgs), gt_boxes, gt_labels, gt_mask, gt_masks)
    assert torch.isfinite(loss) and len(parts) == 5
    loss.backward()
    assert any(p.grad is not None for p in seg_m.head.proto.parameters())
    assert seg_m.head.mask_towers[0][0].conv.weight.grad is not None

    seg_m.eval()
    with torch.no_grad():
        ref = seg_m(x[:1])
        wrap = CleanExportWrapper(seg_m, imgsz=128).eval()
        fused = wrap(x[:1])
    assert len(ref) == 4 and len(fused) == 4
    for r, f in zip(ref, fused):
        assert (r - f).abs().max().item() < 1e-4

    out_dir = tmp_path / "seg_smoke"
    res = subprocess.run(
        [
            sys.executable, "-m", "ly26.core",
            "--task", "seg", "--size", "n", "--head-type", "dense", "--p2-fusion",
            "--no-pretrained", "--init-ckpt", str(det_ckpt),
            "--dataset", "synthetic", "--device", "cpu",
            "--imgsz", "128", "--synthetic-train", "8", "--synthetic-val", "4",
            "--epochs", "2", "--batch", "4", "--grad-accum", "1", "--workers", "0",
            "--eval-interval", "1", "--precise-bn", "4", "--close-mosaic", "0",
            "--output-dir", str(out_dir), "--run-name", "seg_smoke",
        ],
        cwd=REPO_ROOT, env=_subprocess_env(), capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert "[init-ckpt] Warm-started" in res.stdout
    assert "seg=" in res.stdout
    assert "mask_mAP50=" in res.stdout
    ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
    assert ckpt["task"] == "seg" and ckpt["num_masks"] == 32


def test_seg_subpixel_alignment_and_p2p3p4(tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("cv2")
    from ly26.core import (
        BaseDetDataset,
        CleanExportWrapper,
        LibreYOLO26,
        SegmentationLoss,
        decode_instance_masks_to_orig,
        load_model_from_checkpoint,
    )

    class _DummyDS(BaseDetDataset):
        def __len__(self):
            return 1

    ds_new = _DummyDS(imgsz=640, augment=False, return_masks=True, soft_masks=True)
    ds_old = _DummyDS(imgsz=640, augment=False, return_masks=True, soft_masks=False)
    cx, cy, r = 113.0, 127.0, 11.0
    ang = np.linspace(0, 2.0 * np.pi, 64, endpoint=False)
    ring = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1).astype(np.float32)
    box = np.array([[cx - r, cy - r, cx + r, cy + r]], dtype=np.float32)
    yy, xx = np.mgrid[0:640, 0:640]
    gt_full = (((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) <= r ** 2).astype(np.uint8)

    m_new = ds_new._rasterize_polys([[ring]], box)[0].astype(np.float32) / 255.0
    m_old = ds_old._rasterize_polys([[ring]], box)[0].astype(np.float32)
    for name, m_arr in [("new", m_new), ("old", m_old)]:
        proto = torch.from_numpy((m_arr - 0.5) * 20.0).unsqueeze(0)
        mc = torch.ones((1, 1), dtype=torch.float32)
        dec = decode_instance_masks_to_orig(
            mc=mc, proto=proto, orig_boxes=torch.from_numpy(box),
            orig_h=640, orig_w=640, imgsz=640, scale=1.0, pad_x=0.0, pad_y=0.0,
        )[0]
        inter = float(np.logical_and(dec > 0, gt_full > 0).sum())
        union = float(np.logical_or(dec > 0, gt_full > 0).sum())
        iou = inter / max(union, 1.0)
        if name == "new":
            iou_new = iou
        else:
            iou_old = iou
    assert iou_new > 0.94, f"Expected sub-pixel aligned IoU > 0.94, got {iou_new:.4f}"
    assert iou_new > iou_old + 0.12, f"Expected big IoU win: new={iou_new:.4f} vs old={iou_old:.4f}"

    m = LibreYOLO26(
        size="n", num_classes=5, pretrained=False, head_type="dense", p2_fusion=True,
        task="seg", num_masks=32, proto_fusion="p2p3p4", mask_ch=96,
    )
    x = torch.rand(2, 3, 128, 128)
    m.train()
    box_o, cls_o, mc_o, protos = m(x)
    assert protos.shape == (2, 32, 32, 32)
    gt_boxes = torch.tensor([[[20.0, 20.0, 60.0, 60.0]], [[40.0, 40.0, 43.0, 43.0]]], dtype=torch.float32)
    gt_labels = torch.tensor([[[1]], [[2]]], dtype=torch.long)
    gt_mask = torch.tensor([[[True]], [[True]]], dtype=torch.bool)
    gt_masks = torch.zeros((2, 1, 32, 32), dtype=torch.uint8)
    gt_masks[0, 0, 5:15, 5:15] = 255
    gt_masks[1, 0, 10:11, 10:11] = 191
    crit = SegmentationLoss(
        num_classes=5, strides=m.head.strides,
        seg_weight=7.5, dice_weight=0.5, soft_masks=True,
    )
    loss, parts = crit((box_o, cls_o, mc_o, protos), gt_boxes, gt_labels, gt_mask, gt_masks)
    assert torch.isfinite(loss) and len(parts) == 5
    loss.backward()
    assert m.head.proto.p2_proj.conv.weight.grad is not None
    assert m.head.proto.p4_proj.conv.weight.grad is not None

    m.eval()
    with torch.no_grad():
        ref = m(x[:1])
        wrap = CleanExportWrapper(m, imgsz=128).eval()
        fused = wrap(x[:1])
    for r, f in zip(ref, fused):
        assert (r - f).abs().max().item() < 1e-4

    ckpt_path = tmp_path / "seg_roundtrip.pt"
    torch.save({
        "size": "n", "num_classes": 5, "head_type": "dense", "p2_fusion": True,
        "task": "seg", "num_masks": 32, "proto_fusion": "p2p3p4", "mask_ch": 96,
        "backbone": m.backbone_name, "neck_type": m.neck_type, "neck_act": m.neck_act,
        "neck_depth": m.neck_depth, "neck_channels": list(m.neck_channels),
        "model": m.state_dict(), "ema_model": m.state_dict(),
    }, ckpt_path)
    m2, _ = load_model_from_checkpoint(ckpt_path, device="cpu", use_ema=True)
    assert m2.proto_fusion == "p2p3p4" and m2.mask_ch == 96


def test_default_direct_l1_loss_and_base_config():
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import DetectionLoss, LibreYOLO26, SegmentationLoss

    base_cfg = load_config(REPO_ROOT / "configs/det/base.yaml")
    assert base_cfg["l1_weight"] == 0.75

    m = LibreYOLO26(size="m", num_classes=80, pretrained=False, head_type="dense").train()
    crit = DetectionLoss(num_classes=80)
    assert crit.l1_weight == 0.75

    img = torch.randn(2, 3, 256, 256)
    gt_boxes = torch.tensor([[[20.0, 20.0, 120.0, 140.0]], [[40.0, 50.0, 220.0, 210.0]]])
    gt_labels = torch.tensor([[[1]], [[4]]])
    gt_mask = torch.tensor([[[True]], [[True]]])
    loss, (_, _, _, l_l1) = crit(m(img), gt_boxes, gt_labels, gt_mask)
    assert torch.isfinite(loss) and l_l1.item() > 0.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.head.box_towers.parameters())

    seg = LibreYOLO26(size="n", num_classes=5, pretrained=False, head_type="dense", task="seg").train()
    seg_crit = SegmentationLoss(num_classes=5)
    assert seg_crit.l1_weight == 0.75
    gt_masks = torch.zeros((2, 1, 64, 64), dtype=torch.uint8)
    gt_masks[0, 0, 5:35, 5:30] = 255
    gt_masks[1, 0, 12:52, 10:55] = 255
    seg_loss, (_, _, _, seg_l1, _) = seg_crit(seg(img), gt_boxes, gt_labels, gt_mask, gt_masks)
    assert torch.isfinite(seg_loss) and seg_l1.item() > 0.0


def test_p5_context_blocks() -> None:
    """Verify accelerator-friendly peg_bn_attn P5 context block fuse parity."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import LibreYOLO26

    model = LibreYOLO26(
        size="n",
        pretrained=False,
        p5_context="peg_bn_attn",
    ).eval()
    assert model.p5_context == "peg_bn_attn"
    assert model.neck.p5_ctx is not None
    x = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        y_pre = model(x)
    model.fuse()
    with torch.no_grad():
        y_post = model(x)
    max_diff = max((a - b).abs().max().item() for a, b in zip(y_pre[0], y_post[0]))
    assert max_diff < 1e-4, f"peg_bn_attn fuse parity failed: {max_diff}"


def test_late_training_flags():
    """Verify the flags for the last epochs parse, round-trip via config.py, and control gpu_prepare_batch."""
    torch = pytest.importorskip("torch")
    from ly26.core import gpu_prepare_batch, parse_args

    cfg = load_config(REPO_ROOT / "configs/det/m.yaml")
    argv = config_to_cli_args(cfg)
    old_argv = sys.argv
    try:
        sys.argv = ["core.py", *argv]
        args = parse_args()
    finally:
        sys.argv = old_argv
    assert args.run_name == cfg["run_name"]

    imgs = torch.full((4, 3, 32, 32), 120, dtype=torch.uint8)
    imgs[:, :, :, :16] = 40
    boxes = torch.tensor([[[2.0, 4.0, 10.0, 12.0]]] * 4, dtype=torch.float32)
    labels = torch.zeros((4, 1), dtype=torch.int64)
    mask = torch.ones((4, 1), dtype=torch.bool)

    out_img, out_boxes, _, _ = gpu_prepare_batch(
        imgs.clone(), boxes.clone(), labels.clone(), mask.clone(),
        device=torch.device("cpu"), imgsz=32, augment=True, hsv_aug=False, hflip_aug=False,
    )
    assert torch.allclose(out_img, imgs.float() / 255.0, atol=1e-6)
    assert torch.allclose(out_boxes, boxes, atol=1e-6)

    out_img2, _, _, _ = gpu_prepare_batch(
        imgs.clone(), boxes.clone(), labels.clone(), mask.clone(),
        device=torch.device("cpu"), imgsz=32, augment=True, hsv_aug=False, hflip_aug=True,
    )
    uniq = torch.unique(out_img2)
    assert len(uniq) == 2 and torch.allclose(uniq, torch.tensor([40.0 / 255.0, 120.0 / 255.0]), atol=1e-5)


def test_scdown_sppf_pan_p5_attn_and_muadamw():
    """Verify SCDown, SPPF shortcut, 2nd P5 attn, fuse parity, and MuAdamW."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from ly26.core import LibreYOLO26, MuAdamW, build_optimizer

    m = LibreYOLO26(
        size="n",
        num_classes=80,
        pretrained=False,
        head_type="dw_cls",
        neck_type="csp",
        neck_act="silu",
        neck_depth=1,
        neck_channels=(96, 160, 256),
        p5_context="peg_bn_attn",
        neck_down="scdown",
        sppf_shortcut=True,
        pan_p5_context="peg_bn_attn",
        signed_ltrb=True,
    )
    x = torch.randn(2, 3, 128, 128)
    m.train()
    opt = build_optimizer(m, lr=1e-3, lr_backbone_mult=0.05, weight_decay=0.05, fused=False, optimizer="muadamw")
    assert isinstance(opt, MuAdamW)
    muon_groups = [g for g in opt.param_groups if g.get("use_muon")]
    adam_groups = [g for g in opt.param_groups if not g.get("use_muon")]
    assert len(muon_groups) >= 2 and len(adam_groups) >= 2
    outs = m(x)
    loss = sum(t.square().mean() for grp in outs for t in grp)
    loss.backward()
    opt.step()
    opt.zero_grad()

    m.eval()
    m_fused = copy.deepcopy(m).eval().fuse()
    with torch.no_grad():
        ref = m(x)
        got = m_fused(x)
    for r, g in zip(ref, got):
        assert torch.allclose(r, g, atol=1e-4, rtol=1e-4), f"max diff={(r - g).abs().max().item()}"
