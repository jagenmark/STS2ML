// Optional, read-only helpers for repeated inspection in a warm Node REPL.
import { closeSync, fstatSync, openSync, readSync } from 'node:fs';

function snapshot(path, inspect) {
  const fd = openSync(path, 'r');
  try {
    const { size } = fstatSync(fd);
    return inspect(fd, size);
  } finally {
    closeSync(fd);
  }
}

function readBlock(fd, offset, length, buffer) {
  let done = 0;
  while (done < length) {
    const n = readSync(fd, buffer, done, length - done, offset + done);
    if (!n) throw new Error('Log truncated during read');
    done += n;
  }
  return buffer.subarray(0, length);
}

// Physical LF count only. A partial trailing row is reported separately.
export function lineProgress(path) {
  return snapshot(path, (fd, size) => {
    const buffer = Buffer.allocUnsafe(1024 * 1024);
    let lines = 0;
    let partial = false;
    for (let offset = 0; offset < size; offset += buffer.length) {
      const block = readBlock(fd, offset, Math.min(buffer.length, size - offset), buffer);
      for (let i = block.indexOf(10); i >= 0; i = block.indexOf(10, i + 1)) lines++;
      partial = block.at(-1) !== 10;
    }
    return { lines, partial };
  });
}

// Read exactly one reference row and the requested updates from a single segment.
export function recentRate(path, updates) {
  if (!Number.isSafeInteger(updates) || updates < 1) throw new RangeError('Invalid update count');
  return snapshot(path, (fd, size) => {
    const chunks = [];
    let end = size;
    let needed = updates + 2; // Include the delimiter before the reference, if present.
    while (end && needed) {
      const start = Math.max(0, end - 65536);
      const block = readBlock(fd, start, end - start, Buffer.allocUnsafe(end - start));
      if (end === size && block.at(-1) !== 10) throw new Error('Unterminated metrics row');
      let i = block.length;
      while (i > 0 && needed) {
        i = block.lastIndexOf(10, i - 1);
        if (i < 0) break;
        needed--;
      }
      chunks.push(needed ? block : block.subarray(i + 1));
      end = start;
    }
    if (needed > 1) throw new Error('Insufficient metrics history');
    const text = new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks.reverse()));
    const rows = text.slice(0, -1).split('\n').map(line => JSON.parse(line));
    let decisions = 0;
    for (const [i, row] of rows.entries()) {
      if (!Number.isSafeInteger(row.version) || !Number.isFinite(row.learner_end) ||
          (i && (row.version !== rows[i - 1].version + 1 ||
                 row.learner_end <= rows[i - 1].learner_end ||
                 !Number.isSafeInteger(row.unique) || row.unique < 0))) {
        throw new Error('Invalid or nonconsecutive metrics');
      }
      if (i) decisions += row.unique;
    }
    const first = rows[0], last = rows.at(-1);
    const seconds = last.learner_end - first.learner_end;
    return { from: first.version, to: last.version, decisions, seconds, perSecond: decisions / seconds };
  });
}
