import test from 'node:test';
import assert from 'node:assert/strict';
import { resourceSettings } from '../server/native-resources.mjs';

test('strata-poly is never given --pool-workers, which it refuses', () => {
  const hardware = { cpu: { cores: 6 }, memory: { totalGb: 32 }, gpus: [{ vramGb: 8, backend: 'cuda' }] };
  for (const profile of ['work', 'performance']) {
    const out = resourceSettings({ exe: '/x/strata-poly', args: ['--model', 'm.gguf', '--pool-workers', '5'] }, hardware, profile);
    assert.ok(!out.args.includes('--pool-workers'), profile);
  }
});
