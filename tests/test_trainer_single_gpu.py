import importlib
import sys
import types
from unittest.mock import MagicMock, patch


class _FakeDDP:
    def __init__(self, module):
        self.module = module

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class _FakeDataParallel:
    def __init__(self, module):
        self.module = module

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class _FakeTensor:
    def __init__(self, shape=(1, 2, 3, 4, 4)):
        self._shape = shape

    def to(self, *args, **kwargs):
        return self

    def float(self):
        return self

    def contiguous(self):
        return self

    def clone(self):
        return _FakeTensor(self._shape)

    def size(self):
        return self._shape

    def view(self, *args):
        return self

    def item(self):
        return 0.0

    def backward(self):
        return None

    def detach(self):
        return self

    def cpu(self):
        return self

    def __getitem__(self, key):
        return self

    def __setitem__(self, key, value):
        return None

    def __sub__(self, other):
        return self

    def __rsub__(self, other):
        return self

    def __mul__(self, other):
        return self

    def __rmul__(self, other):
        return self

    def __add__(self, other):
        return self

    def __radd__(self, other):
        return self

    def __truediv__(self, other):
        return self


def _import_trainer_module(module_name):
    """Import a trainer module, stubbing heavy ML modules only if unavailable."""
    try:
        return importlib.import_module(module_name)
    except (ImportError, AttributeError, OSError):
        sys.modules.pop(module_name, None)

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
        "model.canny",
        "model.canny.canny_filter",
        "model.modules",
        "model.modules.flow_comp_raft",
        "model.recurrent_flow_completion",
        "RAFT",
        "RAFT.utils",
        "RAFT.utils.flow_viz_pt",
    ]:
        stubs[name] = _make_pkg(name)

    stubs["torch"].nn = stubs["torch.nn"]
    stubs["torch"].mean = lambda x: _FakeTensor((1,))
    stubs["torch.nn"].Module = object
    stubs["torch.nn"].L1Loss = MagicMock
    stubs["torch.nn"].DataParallel = _FakeDataParallel
    stubs["torch.nn.parallel"].DistributedDataParallel = _FakeDDP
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
    stubs["model.canny.canny_filter"].Canny = MagicMock
    stubs["model.modules.flow_comp_raft"].RAFT_bi = MagicMock
    stubs["model.modules.flow_comp_raft"].FlowLoss = MagicMock
    stubs["model.modules.flow_comp_raft"].EdgeLoss = MagicMock
    stubs["model.recurrent_flow_completion"].RecurrentFlowCompleteNet = MagicMock
    stubs["RAFT.utils.flow_viz_pt"].flow_to_image = MagicMock

    sys.modules.pop(module_name, None)
    with patch.dict(sys.modules, stubs):
        return importlib.import_module(module_name)


def _make_trainer_instance(trainer_mod, net_g, no_dis=True):
    trainer = trainer_mod.Trainer.__new__(trainer_mod.Trainer)
    trainer.iteration = 0
    trainer.num_local_frames = 2
    trainer.num_ref_frames = 1
    trainer.interp_mode = "nearest"
    trainer.summary = {}
    trainer.gen_writer = None
    trainer.dis_writer = None
    trainer.train_args = {"log_freq": 100, "save_freq": 1000, "iterations": 10}
    trainer.config = {
        "device": "cpu",
        "distributed": False,
        "global_rank": 1,
        "model": {"no_dis": no_dis},
        "losses": {
            "hole_weight": 1,
            "valid_weight": 1,
            "flow_weight": 1,
            "perceptual_weight": 0,
            "adversarial_weight": 0.01,
        },
    }
    trainer.netG = net_g
    trainer.optimG = MagicMock()
    trainer.scheG = MagicMock()
    trainer.fix_raft = MagicMock(return_value=(_FakeTensor(), _FakeTensor()))
    trainer.fix_flow_complete = MagicMock()
    trainer.fix_flow_complete.forward_bidirect_flow.return_value = (
        (_FakeTensor(), _FakeTensor()),
        None,
    )
    trainer.fix_flow_complete.combine_flow.return_value = (
        _FakeTensor(),
        _FakeTensor(),
    )
    trainer.l1_loss = MagicMock(return_value=_FakeTensor((1,)))
    trainer.flow_loss = MagicMock(
        return_value=(_FakeTensor((1,)), _FakeTensor((1,)))
    )
    trainer.edge_loss = MagicMock(return_value=_FakeTensor((1,)))
    trainer.get_edges = MagicMock(return_value=_FakeTensor())
    batch = (
        _FakeTensor(),
        _FakeTensor((1, 2, 1, 4, 4)),
        ["None"],
        ["None"],
        ["vid"],
    )
    trainer.prefetcher = MagicMock()
    trainer.prefetcher.next.side_effect = [batch, None]
    return trainer


class _UnwrappedNetG:
    """Simulates InpaintGenerator or RecurrentFlowCompleteNet without .module."""

    def __init__(self):
        self.img_prop_calls = 0
        self.bidir_calls = 0

    def img_propagation(
        self,
        masked_local_frames,
        pred_flows_bi,
        local_masks,
        interpolation="nearest",
    ):
        self.img_prop_calls += 1
        return _FakeTensor(), _FakeTensor()

    def forward_bidirect_flow(self, gt_flows_bi, local_masks):
        self.bidir_calls += 1
        return (_FakeTensor(), _FakeTensor()), (_FakeTensor(), _FakeTensor())

    def __call__(self, *args, **kwargs):
        return _FakeTensor()


def test_trainer_single_gpu_unwrapped_netg_in_train_epoch():
    trainer_mod = _import_trainer_module("core.trainer")
    net_g = _UnwrappedNetG()
    trainer = _make_trainer_instance(trainer_mod, net_g)

    trainer._train_epoch(pbar=MagicMock())

    assert net_g.img_prop_calls == 1


def test_trainer_ddp_wrapped_netg_in_train_epoch():
    trainer_mod = _import_trainer_module("core.trainer")
    inner_net_g = _UnwrappedNetG()
    wrapped_net_g = _FakeDDP(inner_net_g)
    trainer = _make_trainer_instance(trainer_mod, wrapped_net_g)
    with (
        patch.object(trainer_mod, "DDP", _FakeDDP),
        patch.object(trainer_mod.torch.nn, "DataParallel", _FakeDataParallel),
    ):
        trainer._train_epoch(pbar=MagicMock())

    assert inner_net_g.img_prop_calls == 1


def test_flow_trainer_single_gpu_unwrapped_netg_in_train_epoch():
    trainer_mod = _import_trainer_module("core.trainer_flow_w_edge")
    net_g = _UnwrappedNetG()
    trainer = _make_trainer_instance(trainer_mod, net_g)

    trainer._train_epoch(pbar=MagicMock())

    assert net_g.bidir_calls == 1


def test_flow_trainer_ddp_wrapped_netg_in_train_epoch():
    trainer_mod = _import_trainer_module("core.trainer_flow_w_edge")
    inner_net_g = _UnwrappedNetG()
    wrapped_net_g = _FakeDDP(inner_net_g)
    trainer = _make_trainer_instance(trainer_mod, wrapped_net_g)
    with (
        patch.object(trainer_mod, "DDP", _FakeDDP),
        patch.object(trainer_mod.torch.nn, "DataParallel", _FakeDataParallel),
    ):
        trainer._train_epoch(pbar=MagicMock())

    assert inner_net_g.bidir_calls == 1
