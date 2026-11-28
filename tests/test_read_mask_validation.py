import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest


class _FakeImageObj:
    def resize(self, size, resample=None):
        return self

    def convert(self, mode):
        return self


def _import_inference_propainter():
    """Import inference_propainter, stubbing heavy ML modules if unavailable."""
    try:
        return importlib.import_module("inference_propainter")
    except (ImportError, AttributeError, OSError):
        sys.modules.pop("inference_propainter", None)

    stubs = {}

    def _make_pkg(name):
        mod = types.ModuleType(name)
        mod.__path__ = []
        return mod

    for name in [
        "cv2",
        "imageio",
        "numpy",
        "scipy",
        "scipy.ndimage",
        "PIL",
        "PIL.Image",
        "tqdm",
        "torch",
        "torchvision",
        "model",
        "model.modules",
        "model.modules.flow_comp_raft",
        "model.recurrent_flow_completion",
        "model.propainter",
        "model.misc",
        "utils",
        "utils.download_util",
        "core",
        "core.utils",
    ]:
        stubs[name] = _make_pkg(name)

    class _FakeArray(list):
        def astype(self, _dtype):
            return self

        def __mul__(self, other):
            return self

        def __gt__(self, other):
            return self

        def __le__(self, other):
            return self

        def __setitem__(self, key, value):
            return None

    stubs["numpy"].uint8 = int
    stubs["numpy"].array = lambda img: _FakeArray([[0, 0], [0, 0]])
    stubs["scipy"].ndimage = stubs["scipy.ndimage"]
    stubs["scipy.ndimage"].binary_dilation = (
        lambda arr, iterations=1: _FakeArray([[0, 0], [0, 0]])
    )
    stubs["PIL"].Image = stubs["PIL.Image"]
    stubs["PIL.Image"].NEAREST = 0
    stubs["PIL.Image"].open = lambda _path: _FakeImageObj()
    stubs["PIL.Image"].fromarray = lambda _arr: _FakeImageObj()
    stubs["tqdm"].tqdm = lambda x: x
    stubs["model.modules.flow_comp_raft"].RAFT_bi = MagicMock
    stubs["model.recurrent_flow_completion"].RecurrentFlowCompleteNet = MagicMock
    stubs["model.propainter"].InpaintGenerator = MagicMock
    stubs["utils.download_util"].load_file_from_url = MagicMock
    stubs["core.utils"].to_tensors = MagicMock
    stubs["model.misc"].get_device = MagicMock

    sys.modules.pop("inference_propainter", None)
    with patch.dict(sys.modules, stubs):
        return importlib.import_module("inference_propainter")


def _write_mask_files(mask_dir, count):
    mask_dir.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        for i in range(count):
            Image.new("L", (8, 8), color=0).save(mask_dir / f"{i:04d}.png")
    except (ImportError, AttributeError, OSError):
        for i in range(count):
            (mask_dir / f"{i:04d}.png").write_bytes(b"png")


def test_read_mask_rejects_mismatched_mask_count(tmp_path):
    inf_mod = _import_inference_propainter()
    mask_dir = tmp_path / "masks"
    _write_mask_files(mask_dir, 4)

    with pytest.raises(ValueError, match="Number of masks"):
        inf_mod.read_mask(str(mask_dir), length=3, size=(8, 8))


def test_read_mask_rejects_empty_mask_dir(tmp_path):
    inf_mod = _import_inference_propainter()
    mask_dir = tmp_path / "empty_masks"
    mask_dir.mkdir()

    with pytest.raises(ValueError, match="Number of masks"):
        inf_mod.read_mask(str(mask_dir), length=3, size=(8, 8))


def test_read_mask_allows_single_mask_and_matching_count(tmp_path):
    inf_mod = _import_inference_propainter()
    single_dir = tmp_path / "single"
    _write_mask_files(single_dir, 1)
    single_mask = single_dir / "0000.png"

    with patch.object(inf_mod.Image, "fromarray", return_value=_FakeImageObj()):
        flow_masks, masks_dilated = inf_mod.read_mask(
            str(single_mask), length=3, size=(8, 8)
        )
    assert len(flow_masks) == 3
    assert len(masks_dilated) == 3

    mask_dir = tmp_path / "matching"
    _write_mask_files(mask_dir, 3)
    with patch.object(inf_mod.Image, "fromarray", return_value=_FakeImageObj()):
        flow_masks, masks_dilated = inf_mod.read_mask(
            str(mask_dir), length=3, size=(8, 8)
        )
    assert len(flow_masks) == 3
    assert len(masks_dilated) == 3
