import test from 'node:test';
import assert from 'node:assert/strict';
import { computeSleepDisruptionIndex as score } from './src/lib/acousticMath.ts';

test('sleep index examples and cap', () => {
  for (const [leq, lmax, expected] of [[62,62,18.2],[62.56,70,19.7],[62.56,88,49.8],[62.56,87.96,49.7]]) {
    assert.equal(score(leq,lmax,'commercial',23).score, expected);
  }
  assert.equal(score(100,130,'commercial',23).score,100);
  for (const hour of [5,6,21,22]) {
    const night = hour < 6 || hour >= 22;
    const limit = night ? 55 : 65;
    assert.equal(score(limit+7,limit+7,'commercial',hour).score,night ? 18.2 : 14);
  }
});
