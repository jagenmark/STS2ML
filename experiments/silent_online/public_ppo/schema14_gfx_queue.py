"""Private batch broker. Only the collecting parent may create the HIP stream."""
from contextlib import contextmanager
from multiprocessing.shared_memory import SharedMemory
import time
import zlib

import numpy as np

from schema14_gfx_build import packer


WORDS = 512 * 1024
TAG = "public-batch-v1"


@contextmanager
def worker_channel(descriptor, conn):
    folder, name = descriptor
    block = SharedMemory(name=name)
    try:
        client = Client(conn, packer(folder), np.ndarray(WORDS, np.int32, buffer=block.buf))
        try:
            yield client
        finally:
            client.buffer = None
    finally:
        block.close()


class Client:
    """Only unforced menus use the public device trunk. Score each using its own native head."""
    def __init__(self, conn, codec, buffer):
        self.conn, self.codec, self.buffer = conn, codec, buffer

    def begin(self, seq):
        self.seq, self.number = seq, 0
        return self

    def start(self, actor, menu):
        return actor

    def finish(self, menus):
        actor = menus[0][2]
        if any(other is not actor for _, _, other in menus):
            raise RuntimeError("Mixed public actor versions")
        batches = [m.batch for _, m, _ in menus if m.forced is None]
        if not batches:
            return [m.forced for _, m, _ in menus]
        count = sum(len(b["refs"]) for b in batches)
        try:
            if count * 1024 > len(self.buffer):
                raise self.codec.OutsideTile("Large menu")
            used = self.codec.pack(batches, actor.vocab, self.buffer)
            # Keep the pinned sparse codec. The CRC covers the additional
            # per-menu public mode trailer as well as the packed feature rows.
            if getattr(actor, "mode_emb", False):
                if used + len(batches) > len(self.buffer):
                    raise self.codec.OutsideTile("No room for decision modes")
                for batch in batches:
                    mode = batch["mode"]
                    if mode.shape != (1,) or mode.dtype != np.int64 or mode[0] not in (0, 1):
                        raise ValueError("Invalid public decision mode")
                    self.buffer[used] = mode[0]
                    used += 1
            b, h, a, s, terms = map(int, self.buffer[1:6])
            if (s > 384 or b+h+a > 2048
                    or 4*s+5*a+h+2*(b+h+a)+2*terms > 2**18):
                raise self.codec.OutsideTile("Exceeds one eighth of the device workspace")
        except self.codec.OutsideTile:
            return [m.forced if m.forced is not None else actor._score_encoded(m.batch)
                    for _, m, _ in menus]
        self.number += 1
        ticket = (TAG, self.seq, self.number)
        self.conn.send((*ticket, used, zlib.crc32(self.buffer[:used])))
        response = self.conn.recv()
        if (type(response) is not tuple or len(response) != 5 or response[:3] != ticket
                or response[3] != count):
            raise RuntimeError("Wrong public response")
        features = self.buffer[:count*1024].view(np.float32).reshape(count, 1024)
        if response[4] != zlib.crc32(features):
            raise ValueError("Damaged public response")
        offset, results = 0, []
        for _, menu, _ in menus:
            if menu.forced is not None:
                results.append(menu.forced)
            else:
                n = len(menu.batch["refs"])
                macro = np.full(n, menu.batch["macro"][0], dtype=np.bool_)
                results.append(actor.score(features[offset:offset+n], macro))
                offset += n
        return results


class Broker:
    """One bounded shared slot per worker with request, response and CRC ownership."""
    def __init__(self, folder, device):
        self.folder, self.device = folder, device
        self.blocks = {}

    def allocate(self, stack, conn):
        from schema14_workers import _mapping
        block = stack.enter_context(_mapping(4 * WORDS))
        self.blocks[conn] = block
        return self.folder, block.name

    def begin(self, seq, actor):
        self.seq = seq
        self.device.publish(actor)
        self.mode_emb = getattr(actor, "mode_emb", False)
        self.numbers = dict.fromkeys(self.blocks, 0)
        self.stats = dict(batches=0, requests=0, menus=0, actions=0, service_seconds=0.)

    def serve(self, requests):
        start = time.perf_counter()
        packets, answers, modes = [], [], []
        for conn, item in requests:
            tag, seq, number, used, crc = item
            if ((tag, seq, number) != (TAG, self.seq, self.numbers[conn]+1)
                    or type(used) is not int or not 6 <= used <= WORDS):
                raise ValueError("Bad public request ticket")
            self.numbers[conn] = number
            answer = np.ndarray(WORDS, np.int32, buffer=self.blocks[conn].buf)
            wire = answer[:used]
            if (not 0 < wire[3] <= WORDS//1024 or zlib.crc32(wire) != crc):
                raise ValueError("Damaged public request")
            if self.mode_emb:
                count = int(wire[0])
                if not 1 <= count <= 24 or used < 6 + count or not ((wire[-count:] & ~1) == 0).all():
                    raise ValueError("Bad public decision modes")
                modes.extend(wire[-count:].tolist())
                wire = wire[:-count]
            packets.append(wire)
            answers.append(answer)
        features, menus, groups = (self.device.execute(packets, modes=modes) if self.mode_emb
                                   else self.device.execute(packets))
        if len(features) != sum(groups) or len(requests) != len(groups):
            raise ValueError("Bad public batch response")
        offset = 0
        for (conn, item), answer, count in zip(requests, answers, groups, strict=True):
            if answer[3] != count:
                raise RuntimeError("Changed public action count")
            view = answer[:count*1024].view(np.float32).reshape(count, 1024)
            view[:] = features[offset:offset+count]
            conn.send((*item[:3], count, zlib.crc32(view)))
            offset += count
        self.stats["batches"] += 1
        self.stats["requests"] += len(requests)
        self.stats["menus"] += len(menus)
        self.stats["actions"] += len(features)
        self.stats["service_seconds"] += time.perf_counter()-start
