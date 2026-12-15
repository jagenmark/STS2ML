"""Private batch of public Schema 14 menus on one gfx1201 stream.

The public CPU DLL owns the final per-menu policy evaluation. The device sees
only the frozen public trunk, encoded features and references. No sampler,
choice, binding, private field or learner object is accepted by the wire codec.
"""
import ctypes as C
import math
import os

import numpy as np

from schema14_gfx_build import SDK, binary, packer
from schema14_native import PANEL_ABIS, _trunk_shapes


class Program:
    """Keep the module alive until every launch on the caller's stream finishes."""

    def __init__(self, path, stream, codec):
        self.stream = stream
        self.functions = {}
        self.module = C.c_void_p()
        with os.add_dll_directory(str(SDK)):
            self.lib = lib = C.WinDLL(str(SDK / "amdhip64_7.dll"))
        pointer = C.c_void_p
        lib.hipModuleLoadData.argtypes = [C.POINTER(pointer), pointer]
        lib.hipModuleUnload.argtypes = [pointer]
        lib.hipModuleGetFunction.argtypes = [C.POINTER(pointer), pointer, C.c_char_p]
        lib.hipModuleLaunchKernel.argtypes = [pointer, *([C.c_uint]*7), pointer,
                                              C.POINTER(pointer), pointer]
        lib.hipGetErrorString.argtypes = [C.c_int]
        lib.hipGetErrorString.restype = C.c_char_p
        self.commands = codec.Commands(lib.hipModuleLaunchKernel, stream.cuda_stream)
        self.check(lib.hipModuleLoadData(C.byref(self.module), path.read_bytes()))

    def check(self, code):
        if code:
            raise RuntimeError(f"HIP {code} {self.lib.hipGetErrorString(code)!r}")

    def close(self):
        if self.module:
            self.stream.synchronize()
            self.check(self.lib.hipModuleUnload(self.module))
            self.module = C.c_void_p()
            self.functions.clear()

    def launch(self, name, grid_x, grid_y, threads, *arguments):
        function = self.functions.get(name)
        if function is None:
            function = C.c_void_p()
            self.check(self.lib.hipModuleGetFunction(C.byref(function), self.module, name.encode()))
            self.functions[name] = function
        # Arguments are either 64-bit addresses or positive 32-bit sizes.
        # HIP copies the parameter's declared width during the enqueue.
        self.commands.append(function.value, grid_x, grid_y, threads, arguments)


def public_weights(actor):
    """Read the frozen panel in its actual ABI layout, including borrowed publications."""
    if actor.config != (256, 4, 4, 512) or actor._dll.schema14_abi_version() not in PANEL_ABIS:
        raise ValueError("Expected the pinned phase 2 panel")
    shapes = _trunk_shapes(actor.vocab, 256, 4, 512, actor.mode_emb)
    parts = []
    offsets = {}
    size = 0
    for (name, shape), panel in zip(shapes.items(), actor._trunk.panels, strict=True):
        if panel.dtype != np.float32 or panel.flags.writeable or panel.size != math.prod(shape):
            raise ValueError("Invalid public actor panel")
        if name not in ("feature.weight", "mode_emb.weight") and len(shape) == 2:
            # DLL output channel groups are [N/32, K, 32].
            panel = panel.reshape(-1, shape[1], 32).transpose(1, 0, 2)
        parts.append(panel.ravel())
        offsets[name] = 4*size
        size += panel.size
    offsets["cdf"] = 4*size
    parts.append(np.array([.5*math.erfc(i/(2048.*math.sqrt(2.))) for i in range(12290)], np.float32))
    result = np.concatenate(parts)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite trunk weights")
    return result, offsets


class DeviceActor:
    """One bounded batch at a time on the same GPU as the training process."""

    WORDS = 2**21
    MAX_SHORT = 3072
    MAX_FEATURE_ROWS = 16384
    MAX_CHOICES = 4096

    def __init__(self, folder, actor, stream):
        import torch
        self.torch = torch
        self.stream = stream
        self.device = stream.device
        props = torch.cuda.get_device_properties(self.device)
        if not str(getattr(props, "gcnArchName", "")).startswith("gfx1201"):
            raise ValueError("The private batch program requires gfx1201")
        self.codec = packer(folder)
        self.vocab = actor.vocab
        self.program = Program(binary(folder), stream, self.codec)
        with torch.cuda.stream(stream):
            self.host = torch.empty(self.WORDS, dtype=torch.int32, pin_memory=True)
            self.wire = torch.empty_like(self.host, device=self.device)
            self.numpy = self.host.numpy()
            self.answers = torch.empty((self.MAX_CHOICES, 1024), dtype=torch.float32, pin_memory=True)
            self.out = self.answers.numpy()
            self.buffers = {}
            for name, count, width in (
                    ("records", self.MAX_FEATURE_ROWS, 256), ("hist", self.MAX_FEATURE_ROWS, 256),
                    ("x", self.MAX_SHORT, 256), ("norm", self.MAX_SHORT, 256),
                    ("qkv", self.MAX_SHORT, 768), ("mix", max(self.MAX_SHORT, self.MAX_CHOICES), 256),
                    ("features", self.MAX_CHOICES, 1024), ("queries", self.MAX_CHOICES, 256)):
                self.buffers[name] = torch.empty((count, width), device=self.device, dtype=torch.float32)
            self.ptr = {k: v.data_ptr() for k, v in self.buffers.items()}
            self.publish(actor)

    def publish(self, actor):
        if actor.vocab != self.vocab:
            raise ValueError("Changed vocabulary")
        data, offsets = public_weights(actor)
        with self.torch.cuda.stream(self.stream):
            self.weights = self.torch.from_numpy(data).to(self.device)
            self.w = {key: self.weights.data_ptr() + offset for key, offset in offsets.items()}
        self.stream.synchronize()

    def close(self):
        self.program.close()

    def _submit(self, counts, offsets, menus=(), modes=None):
        b, h, a, s = counts
        launch = self.program.launch
        data, p, w = self.wire.data_ptr(), self.ptr, self.w
        live, spans, cross, refs, scale, rows, ids, coeff = (data + 4*i for i in offsets)

        def fc(kernel, name, n, columns, src, dst, extra=0):
            launch(kernel, columns//64, (n+7)//8, 64, n, src,
                   w[name+".weight"], w[name+".bias"], extra, dst)

        def norm(name):
            launch("norm", (s+15)//16, 1, 128, p["x"], w[name+".weight"],
                   w[name+".bias"], p["norm"], s)

        launch("embed", b+h+a, 1, 256, rows, ids, coeff, w["feature.weight"], p["records"])
        if h:
            fc("history", "history", h, 256, p["records"] + b*1024, p["hist"], w["cdf"])
        launch("combine", s, 1, 256, live, w["cls"], p["records"], p["hist"], scale, p["x"])
        for i in range(4):
            block = f"blocks.{i}."
            norm(block+"norm1")
            fc("qkv", block+"qkv", s, 768, p["norm"], p["qkv"])
            launch("attend", s, 4, 128, spans, p["qkv"], p["mix"])
            fc("project", block+"proj", s, 256, p["mix"], p["x"], p["x"])
            norm(block+"norm2")
            fc("up", block+"fc1", s, 512, p["norm"], p["qkv"], w["cdf"])
            fc("down", block+"fc2", s, 256, p["qkv"], p["x"], p["x"])
        norm("final_norm")
        fc("kv", "kv", s, 512, p["norm"], p["qkv"])
        if modes is not None:
            # One block of add_read adds exactly 256 FP32 elements. Change
            # only CLS after KV and before gather/query. At most 38 + 24
            # launches fit in the pinned 64-command queue.
            for (cls, _, _, _), mode in zip(menus, modes, strict=True):
                launch("add_read", 1, 1, 256, p["norm"] + cls*1024,
                       w["mode_emb.weight"] + mode*1024)
        launch("gather", a, 1, 256, refs, p["records"] + (b+h)*1024, p["norm"], p["features"])
        fc("query", "query", a, 256, p["features"], p["queries"])
        launch("cross_read", a, 1, 128, cross, p["queries"], p["qkv"], p["mix"])
        fc("readout", "read", a, 256, p["mix"], p["queries"])
        launch("add_read", a, 1, 256, p["features"], p["queries"])

    def execute(self, packets, *, modes=None):
        """Return a borrowed candidate matrix until the next call."""
        counts, offsets, used, menus, groups = self.codec.assemble(packets, self.vocab, self.numpy)
        b, h, a, s = counts
        if (("mode_emb.weight" not in self.w) != (modes is None)
                or modes is not None and (len(modes) != len(menus)
                                          or any(type(m) is not int or m not in (0, 1) for m in modes))):
            raise ValueError("Missing or invalid public decision modes")
        if s > self.MAX_SHORT or b+h+a > self.MAX_FEATURE_ROWS or a > self.MAX_CHOICES:
            raise self.codec.OutsideTile("Outside device batch capacity")
        with self.torch.cuda.stream(self.stream):
            self.wire[:used].copy_(self.host[:used], non_blocking=True)
            self.program.commands.clear()
            self._submit(counts, offsets, menus, modes)
            self.program.check(self.program.commands.submit())
            self.answers[:a].copy_(self.buffers["features"][:a], non_blocking=True)
        self.stream.synchronize()
        if not np.isfinite(self.out[:a]).all():
            raise FloatingPointError("Nonfinite public actor output")
        return self.out[:a], menus, groups
