import test from 'node:test';
import assert from 'node:assert/strict';
import { withShapeEngine } from '../server/control-runtime.mjs';

test('a usable model-shape engine counts when no generic engine package is installed', () => {
  const base = { usable: false, notice: 'No engine for this PC', installed: [], problems: [], platform: 'macos-x86_64' };
  const shapes = [{ usable: true, engine: { version: '0.1.91', platform: 'macos-x86_64', backend: 'cuda' } }];
  const out = withShapeEngine({ ...base, shapes });
  assert.equal(out.usable, true); assert.equal(out.notice, null); assert.equal(out.engine.version, '0.1.91');
  assert.equal(withShapeEngine(base).usable, false);
  assert.equal(withShapeEngine({ ...base, shapes, installed: [{}] }).usable, false);
});
