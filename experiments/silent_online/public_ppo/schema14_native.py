"""Isolated Schema 14 public CPU actor (S14-05).

Build using schema14_native_build.py --test. Pass its explicit private DLL
path, a CPU PublicTrunk and a CPU PublicPolicy to NativeActor. Optionally supply
the public actor state dict as behavior to use lagged weights with those module
shapes. Ordinary callers receive an owned frozen FP32 snapshot. ABI 6 also
packs 32-channel matrices as BF16 pairs with FP32 accumulators. Only the local
worker context borrows a CRC-checked publication in DLL layout until the last
lane completes. Never retain this borrowed actor outside _load. Construct a new actor
after a checkpoint reload or update. Keep sources fixed during export. The caller owns the
matching frozen vocabulary, command bindings and sampling.

actor.forward(collate_public(examples, vocab)) returns NumPy context [B,D],
candidates [N,4D] and logits [N] in original legal order. The same interface
accepts contiguous NumPy batches. Only export needs Torch. No private features,
critic, production ABI, priors, implicit fallback or environment DLL lookup.
"""

import ctypes as C
from pathlib import Path
from threading import local

import numpy as np


ABI = 0x000E0003
PANEL_ABI = 0x000E0004
MODE_ABI = 0x000E0005
BF16_ABI = 0x000E0006
MODE_ABIS = (MODE_ABI, BF16_ABI)
PANEL_ABIS = (PANEL_ABI, *MODE_ABIS)
BF16_DLL = Path(__file__).resolve().parents[3] / "artifacts/schema14-native-mode-bf16-v1/schema14_native.dll"
BF16_SHA = "560b99c21c6e84c3550baf9e12f637d2a8b470e7947b62c2c792cb3765af78b9"


def bf16_available(dll):
    dll.schema14_bf16_supported.argtypes = []
    dll.schema14_bf16_supported.restype = C.c_int
    return bool(dll.schema14_bf16_supported())


def checked_bf16():
    """Only for explicitly requested collection. Never change evaluation's DLL."""
    import hashlib
    if hashlib.sha256(BF16_DLL.read_bytes()).hexdigest() != BF16_SHA:
        raise ValueError("BF16 DLL mismatch")
    dll = C.CDLL(str(BF16_DLL))
    if dll.schema14_abi_version() != BF16_ABI:
        raise ValueError("BF16 ABI mismatch")
    return BF16_DLL if bf16_available(dll) else None


_FIELDS = {
    "public_ids": np.int64, "public_weights": np.float32, "valid": np.bool_,
    "action_ids": np.int64, "action_weights": np.float32, "refs": np.int64,
    "history_age": np.int64, "macro": np.bool_, "mode": np.int64, "owner": np.int64,
}


def _library(path):
    dll = C.CDLL(str(Path(path).resolve(strict=True)))
    dll.schema14_abi_version.argtypes = []
    dll.schema14_abi_version.restype = C.c_int
    abi = dll.schema14_abi_version()
    if abi not in (ABI, *PANEL_ABIS):
        raise OSError("Incompatible Schema 14 actor ABI")
    if abi == BF16_ABI and not bf16_available(dll):
        raise OSError("AVX-512 BF16 unavailable")
    dll.schema14_init.argtypes = []
    dll.schema14_init.restype = None
    dll.schema14_init()
    dll.schema14_encode.argtypes = [C.c_void_p] * 12 + [C.c_size_t]
    dll.schema14_encode.restype = C.c_int
    dll.schema14_policy.argtypes = [C.c_int, C.c_int] + [C.c_void_p] * 5 + [C.c_size_t]
    dll.schema14_policy.restype = C.c_int
    if hasattr(dll, "schema14_single"):
        dll.schema14_single.argtypes = [C.c_void_p]*12 + [C.c_size_t]
        dll.schema14_single.restype = C.c_int
    return dll


def _pair(name, out, inputs=None):
    weight = (out,) if inputs is None else (out, inputs)
    return {name + ".weight": weight, name + ".bias": (out,)}


def _trunk_shapes(vocab, d, layers, ffn, mode_emb=False):
    shapes = {"feature.weight": (vocab, d), "cls": (d,)}
    for i in range(layers):
        prefix = f"blocks.{i}."
        for name, dims in (("norm1", (d,)), ("qkv", (3*d, d)), ("proj", (d, d)),
                           ("norm2", (d,)), ("fc1", (ffn, d)), ("fc2", (d, ffn))):
            shapes.update(_pair(prefix + name, *dims))
    shapes.update(_pair("final_norm", d))
    shapes.update(_pair("query", d, 4*d))
    shapes.update(_pair("kv", 2*d, d))
    shapes.update(_pair("read", d, d))
    shapes.update(_pair("history", d, d))
    if mode_emb:
        shapes["mode_emb.weight"] = (2, d)
    return shapes


def _policy_shapes(d):
    shapes = {}
    for name in ("cand_mlp", "cand_mlp_m"):
        shapes.update(_pair(name + ".0", 2*d, 4*d))
        shapes.update(_pair(name + ".2", 1, 2*d))
    return shapes


def actor_layout(vocab, config, mode_emb=False):
    d, heads, layers, ffn = config
    if (any(type(n) is not int for n in (vocab, *config)) or vocab < 1
            or not (1 <= d <= 4096 and 1 <= heads <= d and d % heads == 0
                    and 1 <= layers <= 256 and 1 <= ffn <= 16384)):
        raise ValueError("Unsupported native trunk configuration")
    return _trunk_shapes(vocab, d, layers, ffn, mode_emb), _policy_shapes(d)


def _array(name, value, dtype):
    if hasattr(value, "detach"):
        if value.device.type != "cpu":
            raise ValueError(f"{name} must be on CPU")
        value = value.detach().numpy()
    if not isinstance(value, np.ndarray) or value.dtype != dtype:
        raise ValueError(f"Expected {name} with dtype {dtype}")
    if dtype == np.float32 and not np.isfinite(value).all():
        raise ValueError(f"Nonfinite {name}")
    if value.flags.c_contiguous and value.flags.aligned:
        return value
    return np.require(value, requirements=["C", "A"])


def publication_layout(name, shape, abi):
    if abi == BF16_ABI and name != "feature.weight" and len(shape) == 2 and shape[0] % 32 == 0:
        out, depth = shape
        return (out // 32, depth // 2, 32, 2), np.uint16
    return shape, np.float32


def _bf16_panel(value):
    # Round FP32 to nearest even before pairing adjacent inputs per channel.
    bits = value.view(np.uint32)
    rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    if np.any((rounded & 0x7fff) >= 0x7f80):
        raise ValueError("Overflow in BF16 panel")
    return rounded.reshape(-1, 32, value.shape[1] // 2, 2).transpose(0, 2, 1, 3).copy()


class _Weights:
    """Own all arrays for the lifetime of the ABI pointer table."""

    def __init__(self, state, shapes, panel=False, published=False, bf16=False):
        if state.keys() != shapes.keys():
            raise ValueError(f"Unexpected actor state keys {state.keys() ^ shapes.keys()}")
        self.arrays = []
        for name, shape in shapes.items():
            shape, dtype = publication_layout(name, shape, BF16_ABI if bf16 and published else None)
            value = _array(name, state[name], dtype)
            if dtype == np.uint16 and np.any((value & 0x7fff) >= 0x7f80):
                raise ValueError("Nonfinite BF16 panel")
            if value.shape != shape:
                raise ValueError(f"Expected {name} with shape {shape}")
            snapshot = value if published else value.copy()
            snapshot.flags.writeable = False
            self.arrays.append(snapshot)
        # Checkpoints retain Torch order. Worker mappings arrive in DLL order.
        self.panels = []
        for name, value in zip(shapes, self.arrays, strict=True):
            if (panel and not published and name != "feature.weight" and value.ndim == 2
                    and value.shape[0] % 32 == 0):
                value = (_bf16_panel(value) if bf16 else
                         value.reshape(-1, 32, value.shape[1]).transpose(0, 2, 1).copy())
                value.flags.writeable = False
            self.panels.append(value)
        self.ptr = (C.c_void_p * len(shapes))(*(a.ctypes.data for a in self.panels))


def _batch(batch, vocab):
    if batch.keys() != _FIELDS.keys():
        raise ValueError(f"Unexpected public batch keys {batch.keys() ^ _FIELDS.keys()}")
    data = {k: _array(k, batch[k], dtype) for k, dtype in _FIELDS.items()}
    pub, act = data["public_ids"], data["action_ids"]
    b, t, f = pub.shape
    n, a = act.shape
    if min(b, t, f, n, a) < 1 or t > 65535 or max(b, n, a, f) > 2**31 - 1:
        raise ValueError("Unsupported public batch dimensions")
    for name, shape in (("history_age", (b, t)), ("mode", (b,)), ("valid", (b, t)), ("refs", (n, 2)), ("owner", (n,)), ("macro", (b,)),
                        ("public_weights", pub.shape), ("action_weights", act.shape)):
        if data[name].shape != shape:
            raise ValueError(f"Expected {name} with shape {shape}")
    if data["mode"].min() < 0 or data["mode"].max() > 1:
        raise ValueError("Invalid public decision mode")
    for ids in (pub, act):
        if ids.min() < 0 or ids.max() >= vocab:
            raise ValueError("Feature ID outside frozen vocabulary")
    owner, valid, refs = data["owner"], data["valid"], data["refs"]
    if b == 1:
        if owner.any():
            raise ValueError("Expected packed legal actions grouped by every owner")
    elif owner.min() != 0 or owner.max() != b-1 or not np.isin(np.diff(owner), [0, 1]).all():
        raise ValueError("Expected packed legal actions grouped by every owner")
    if refs.min() < -1 or refs.max() >= t:
        raise ValueError("Empty public memory or invalid reference")
    age = data["history_age"]
    base = valid & (age == 0)
    if (age.min() < -65535 or age.max() > 65535 or (age[~valid] != 0).any()
            or not base.any(1).all() or not ((refs < 0) | base[owner[:, None], refs]).all()):
        raise ValueError("Invalid history age or reference")
    return data


_scratch = local()


def _workspace(size):
    # Reuse across actors on one thread. Never expose a scratch view as output.
    buffer = getattr(_scratch, "buffer", None)
    if buffer is None or buffer.size < size:
        raw = np.empty((1 << (size-1).bit_length()) + 15, np.float32)
        offset = (-raw.ctypes.data % 64) // raw.itemsize
        _scratch.buffer = buffer = raw[offset:]
    return buffer.ctypes.data, buffer.size


class NativeActor:
    """A public CPU snapshot. Each forward allocates independent output arrays."""

    def __init__(self, path, trunk, policy, *, behavior=None):
        from schema14_heads import PublicPolicy
        from schema14_model import PublicTrunk
        from torch import nn

        if type(trunk) is not PublicTrunk or type(policy) is not PublicPolicy:
            raise TypeError("Only PublicTrunk and PublicPolicy can be exported")
        d, heads, layers, ffn = trunk.width, trunk.heads, trunk.layers, trunk.ffn
        if (any(block.heads != heads for block in trunk.blocks)
                or any(m.eps != 1e-5 for m in trunk.modules() if isinstance(m, nn.LayerNorm))):
            raise ValueError("Incompatible attention or normalization")
        for name in ("cand_mlp", "cand_mlp_m"):
            head = getattr(policy, name)
            if len(head) != 3 or type(head[1]) is not nn.GELU or head[1].approximate != "none":
                raise ValueError("Expected exact GELU in both policy heads")
        config = (d, heads, layers, ffn)
        vocab = trunk.feature.num_embeddings
        layout = actor_layout(vocab, config, trunk.mode_emb is not None)
        if behavior is None:
            trunk_state, policy_state = trunk.state_dict(), policy.state_dict()
        else:
            # Bind the actual public behavior checkpoint directly. Never replace
            # learner parameters or silently cast a different precision on load.
            if any(not key.startswith(("trunk.", "policy.")) for key in behavior):
                raise ValueError("Unexpected keys outside public behavior actor")
            trunk_state = {k.removeprefix("trunk."): v for k, v in behavior.items() if k.startswith("trunk.")}
            policy_state = {k.removeprefix("policy."): v for k, v in behavior.items() if k.startswith("policy.")}
        self._bind(path, vocab, config, layout, trunk_state, policy_state)

    @classmethod
    def from_publication(cls, path, vocab, config, trunk_state, policy_state, abi):
        """Borrow an immutable panel exported by the checked parent actor."""
        if type(abi) is not int:
            raise ValueError("Mismatched publication ABI")
        obj = cls.__new__(cls)
        obj._bind(path, vocab, config, actor_layout(vocab, config, abi in MODE_ABIS), trunk_state, policy_state, abi)
        return obj

    def _bind(self, path, vocab, config, layout, trunk_state, policy_state, published_abi=None):
        self.vocab, self.config = vocab, config
        self._dll = _library(path)
        abi = self._dll.schema14_abi_version()
        published = published_abi is not None
        if published and published_abi != abi:
            raise ValueError("Mismatched publication ABI")
        self.mode_emb = abi in MODE_ABIS
        if self.mode_emb != ("mode_emb.weight" in layout[0]):
            raise ValueError("Decision mode and native ABI mismatch")
        if abi == BF16_ABI and config != (256, 4, 4, 512):
            raise ValueError("Unsupported BF16 configuration")
        self._trunk = _Weights(trunk_state, layout[0], abi in PANEL_ABIS, published, abi == BF16_ABI)
        self._policy = _Weights(policy_state, layout[1], abi in PANEL_ABIS, published, abi == BF16_ABI)

    def score(self, candidates, candidate_macro):
        """PublicPolicy parity entry point with one bool per packed candidate."""
        if self._policy is None:
            raise RuntimeError("Actor publication expired")
        x = _array("candidates", candidates, np.float32)
        domain = _array("candidate_macro", candidate_macro, np.bool_)
        d = self.config[0]
        if (x.ndim != 2 or x.shape[1] != 4*d or not 1 <= len(x) < 2**31
                or domain.shape != (len(x),)):
            raise ValueError("Invalid public candidate or domain shape")
        logits = np.empty(len(x), np.float32)
        if not self._dll.schema14_policy(d, len(x), self._policy.ptr, x.ctypes.data,
                                         domain.ctypes.data, logits.ctypes.data,
                                         *_workspace(len(x)*2*d)):
            raise RuntimeError("Schema 14 native policy failed")
        if not np.isfinite(logits).all():
            raise FloatingPointError("Nonfinite native logits")
        return logits

    def encode_and_score(self, encoder, public, menu):
        """Own fresh arrays until scoring returns. Never trust a caller-supplied batch."""
        from schema14_packed import Encoder
        if type(encoder) is not Encoder:
            raise TypeError("Expected the frozen Schema 14 Encoder")
        if self._trunk is None:
            raise RuntimeError("Actor publication expired")
        data = Encoder.__call__(encoder, public, menu)
        return data, self._score_encoded(data)

    def _score_encoded(self, data):
        """For the worker's own fresh Encoder output only. Keep the arrays alive until return."""
        if self._trunk is None:
            raise RuntimeError("Actor publication expired")
        single_fn = getattr(self._dll, "schema14_single", None)
        if single_fn is None:
            return self.forward(data)["logits"]
        pub_ids = data["public_ids"]
        pub_w = data["public_weights"]
        valid = data["valid"]
        hist_age = data["history_age"]
        act_ids = data["action_ids"]
        act_w = data["action_weights"]
        refs = data["refs"]
        b, t, f = pub_ids.shape
        n, a = act_ids.shape
        if b != 1 or min(t, f, n, a) <= 0 or t > 65535 or max(f, n, a, self.vocab) >= 2**31:
            raise ValueError("Invalid single public menu")
        if (pub_ids.dtype != np.int64 or pub_w.dtype != np.float32 or valid.dtype != np.bool_
                or hist_age.dtype != np.int64 or act_ids.dtype != np.int64
                or act_w.dtype != np.float32 or refs.dtype != np.int64
                or not (pub_ids.flags.c_contiguous and pub_w.flags.c_contiguous
                        and valid.flags.c_contiguous and hist_age.flags.c_contiguous
                        and act_ids.flags.c_contiguous and act_w.flags.c_contiguous
                        and refs.flags.c_contiguous)):
            raise ValueError("Invalid encoded array layout")
        d = self.config[0]
        size = (d + n*4*d + (t+1)*(d+max(3*d, self.config[3])+64) + 2*max(n,t+1)*d)
        dims = getattr(_scratch, "dims", None)
        if dims is None:
            _scratch.dims = dims = (C.c_int * 11)()
        dims[0], dims[1], dims[2], dims[3] = self.config
        dims[4], dims[5], dims[6], dims[7], dims[8], dims[9] = t, f, n, a, self.vocab, int(data["macro"][0])
        dims[10] = int(data["mode"][0])
        logits = np.empty(n, np.float32)
        if not single_fn(dims, self._trunk.ptr, self._policy.ptr,
                         pub_ids.ctypes.data, pub_w.ctypes.data, valid.ctypes.data,
                         hist_age.ctypes.data, act_ids.ctypes.data, act_w.ctypes.data,
                         refs.ctypes.data, logits.ctypes.data, *_workspace(size)):
            raise ValueError("Invalid or nonfinite encoded menu")
        return logits

    def forward(self, batch):
        if self._trunk is None:
            raise RuntimeError("Actor publication expired")
        data = _batch(batch, self.vocab)
        owner = data["owner"]
        b, t, f = data["public_ids"].shape
        n, a = data["action_ids"].shape
        d = self.config[0]
        context = np.empty((b, d), np.float32)
        candidates = np.empty((n, 4*d), np.float32)
        start = 0
        rows = t+1
        size = rows*(d+max(3*d, self.config[3])+64) + 2*max(n, rows)*d
        workspace = _workspace(size)
        for i, end in enumerate((n,) if b == 1 else np.bincount(owner).cumsum()):
            shape = (C.c_int * 11)(*self.config, t, f, end-start, a, self.vocab,
                                     int(data["macro"][i]), int(data["mode"][i]))
            arrays = (data["public_ids"][i], data["public_weights"][i], data["valid"][i], data["history_age"][i],
                      data["action_ids"][start:end], data["action_weights"][start:end],
                      data["refs"][start:end], context[i], candidates[start:end])
            if not self._dll.schema14_encode(shape, self._trunk.ptr, *(x.ctypes.data for x in arrays),
                                             *workspace):
                raise RuntimeError("Schema 14 native encoder failed")
            start = end
        logits = self.score(candidates, data["macro"][owner])
        return dict(context=context, candidates=candidates, logits=logits)
