import copy
import importlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _import_core_trainer():
    """Import core.trainer, stubbing heavy ML modules only if unavailable."""
    try:
        return importlib.import_module("core.trainer")
    except (ImportError, AttributeError, OSError):
        sys.modules.pop("core.trainer", None)

    stubs = {}

    def _make_pkg(name):
        mod = types.ModuleType(name)
        mod.__path__ = []
        return mod

    for name in [
        "cv2",
        "numpy",
        "scipy",
        "scipy.ndimage",
        "matplotlib",
        "matplotlib.patches",
        "matplotlib.path",
        "matplotlib.pyplot",
        "torch",
        "torch.nn",
        "torch.nn.functional",
        "torch.nn.parallel",
        "torch.utils",
        "torch.utils.data",
        "torch.utils.data.distributed",
        "torch.utils.tensorboard",
        "torchvision",
        "torchvision.transforms",
        "core.prefetch_dataloader",
        "core.lr_scheduler",
        "core.loss",
        "core.dataset",
        "model",
        "model.modules",
        "model.modules.flow_comp_raft",
        "model.recurrent_flow_completion",
        "RAFT",
        "RAFT.utils",
        "RAFT.utils.flow_viz_pt",
    ]:
        stubs[name] = _make_pkg(name)

    stubs["torch"].nn = stubs["torch.nn"]
    stubs["torch.nn"].Module = object
    stubs["torch.nn"].L1Loss = MagicMock
    stubs["torch.nn.parallel"].DistributedDataParallel = type("DDP", (), {})
    stubs["torch"].nn.DataParallel = type("DataParallel", (), {})
    stubs["torch.utils.data"].Dataset = object
    stubs["torch.utils.data.distributed"].DistributedSampler = MagicMock
    stubs["torch.utils.tensorboard"].SummaryWriter = MagicMock
    stubs["core.prefetch_dataloader"].PrefetchDataLoader = MagicMock
    stubs["core.prefetch_dataloader"].CPUPrefetcher = MagicMock
    stubs["core.lr_scheduler"].MultiStepRestartLR = MagicMock
    stubs["core.lr_scheduler"].CosineAnnealingRestartLR = MagicMock
    stubs["core.loss"].AdversarialLoss = MagicMock
    stubs["core.loss"].PerceptualLoss = MagicMock
    stubs["core.loss"].LPIPSLoss = MagicMock
    stubs["core.dataset"].TrainDataset = MagicMock
    stubs["model.modules.flow_comp_raft"].RAFT_bi = MagicMock
    stubs["model.modules.flow_comp_raft"].FlowLoss = MagicMock
    stubs["model.modules.flow_comp_raft"].EdgeLoss = MagicMock
    stubs["model.recurrent_flow_completion"].RecurrentFlowCompleteNet = MagicMock
    stubs["RAFT.utils.flow_viz_pt"].flow_to_image = MagicMock

    sys.modules.pop("core.trainer", None)
    with patch.dict(sys.modules, stubs):
        return importlib.import_module("core.trainer")


def _base_config():
    config_path = REPO_ROOT / "configs" / "train_propainter.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    config["distributed"] = False
    config["world_size"] = 1
    config["global_rank"] = 0
    config["local_rank"] = 0
    config["device"] = "cpu"
    return config


def test_train_propainter_config_defines_fc_model_path():
    config = _base_config()
    assert config["trainer"]["fc_model_path"] == "weights/recurrent_flow_completion.pth"


def test_trainer_uses_configured_fc_model_path():
    trainer_mod = _import_core_trainer()
    config = copy.deepcopy(_base_config())
    config["trainer"]["fc_model_path"] = "custom/weights/flow_completion.pth"

    mock_fc_cls = MagicMock()
    mock_net_mod = MagicMock()
    with (
        patch.object(trainer_mod, "TrainDataset", MagicMock()),
        patch.object(trainer_mod, "PrefetchDataLoader", MagicMock()),
        patch.object(trainer_mod, "CPUPrefetcher", MagicMock()),
        patch.object(trainer_mod, "AdversarialLoss", MagicMock()),
        patch.object(trainer_mod, "LPIPSLoss", MagicMock()),
        patch.object(trainer_mod, "RAFT_bi", MagicMock()),
        patch.object(trainer_mod, "RecurrentFlowCompleteNet", mock_fc_cls),
        patch.object(trainer_mod, "SummaryWriter", MagicMock()),
        patch.object(trainer_mod.importlib, "import_module", return_value=mock_net_mod),
        patch.object(trainer_mod.Trainer, "setup_optimizers", MagicMock()),
        patch.object(trainer_mod.Trainer, "setup_schedulers", MagicMock()),
        patch.object(trainer_mod.Trainer, "load", MagicMock()),
    ):
        trainer_mod.Trainer(config)

    mock_fc_cls.assert_called_once_with("custom/weights/flow_completion.pth")


def test_trainer_defaults_fc_model_path_when_omitted():
    trainer_mod = _import_core_trainer()
    config = copy.deepcopy(_base_config())
    config["trainer"].pop("fc_model_path", None)

    mock_fc_cls = MagicMock()
    mock_net_mod = MagicMock()
    with (
        patch.object(trainer_mod, "TrainDataset", MagicMock()),
        patch.object(trainer_mod, "PrefetchDataLoader", MagicMock()),
        patch.object(trainer_mod, "CPUPrefetcher", MagicMock()),
        patch.object(trainer_mod, "AdversarialLoss", MagicMock()),
        patch.object(trainer_mod, "LPIPSLoss", MagicMock()),
        patch.object(trainer_mod, "RAFT_bi", MagicMock()),
        patch.object(trainer_mod, "RecurrentFlowCompleteNet", mock_fc_cls),
        patch.object(trainer_mod, "SummaryWriter", MagicMock()),
        patch.object(trainer_mod.importlib, "import_module", return_value=mock_net_mod),
        patch.object(trainer_mod.Trainer, "setup_optimizers", MagicMock()),
        patch.object(trainer_mod.Trainer, "setup_schedulers", MagicMock()),
        patch.object(trainer_mod.Trainer, "load", MagicMock()),
    ):
        trainer_mod.Trainer(config)

    mock_fc_cls.assert_called_once_with("weights/recurrent_flow_completion.pth")
