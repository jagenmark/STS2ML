import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { lineProgress, recentRate } from './agent_logs.mjs';

function fixture(t, data) {
  const dir = mkdtempSync(join(tmpdir(), 'agent-logs-'));
  t.after(() => rmSync(dir, { recursive: true }));
  const path = join(dir, 'sample.jsonl');
  writeFileSync(path, data);
  return path;
}

const row = (version, learner_end, unique, extra = '') =>
  JSON.stringify({ version, learner_end, unique, extra }) + '\r\n';

test('physical lines, including blank lines, and partial writes across blocks', t => {
  const path = fixture(t, '');
  assert.deepEqual(lineProgress(path), { lines: 0, partial: false });
  writeFileSync(path, 'x'.repeat(1024 * 1024 - 1) + '\r\n\n{');
  assert.deepEqual(lineProgress(path), { lines: 2, partial: true });
});

test('exclude the reference decisions, include the first row at offset zero', t => {
  const path = fixture(t, row(5, 1, 90) + row(6, 2, 4) + row(7, 4, 8));
  assert.deepEqual(recentRate(path, 2), {
    from: 5, to: 7, decisions: 12, seconds: 3, perSecond: 4,
  });
  assert.throws(() => recentRate(path, 3), /Insufficient/);
  assert.throws(() => recentRate(path, 0), /Invalid/);
});

test('read only the requested suffix, including long UTF-8 records', t => {
  const path = fixture(t, 'outside window\n' + row(5, 1, 100, '雪'.repeat(50000)) + row(6, 2, 8));
  assert.equal(recentRate(path, 1).perSecond, 8);
  assert.throws(() => recentRate(path, 2), SyntaxError);
});

test('fail on incomplete writes, gaps, nonmonotone clocks and missing counts', t => {
  for (const tail of ['{', row(3, 5, 9), row(2, 4, 3), row(2, 6), row(2, 6, -1)]) {
    const path = fixture(t, row(1, 4, 1) + tail);
    assert.throws(() => recentRate(path, 1), /Unterminated|Invalid/);
  }
});
