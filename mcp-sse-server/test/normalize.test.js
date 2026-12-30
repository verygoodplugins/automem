import test from 'node:test';
import assert from 'node:assert/strict';
import { maskTemporalLinks, maskTemporalLinksInText } from '../parity/normalize.js';

const recall = (...relations) => ({ results: [{ memory_id: 'a', relations }], count: 1 });
const earlier = (id) => ({ id, type: 'PRECEDED_BY', strength: 1, summary: `Memory ${id}.` });

test('maskTemporalLinks ignores which earlier memories were linked', () => {
  assert.deepEqual(
    maskTemporalLinks(recall(earlier('b'), earlier('c'))),
    maskTemporalLinks(recall(earlier('c'), earlier('d')))
  );
});

test('maskTemporalLinks keeps the number of links and every other relation', () => {
  const authored = { id: 'b', type: 'LEADS_TO', strength: 0.9, summary: 'Memory b.' };
  assert.deepEqual(
    maskTemporalLinks(recall(authored, earlier('c'))),
    recall(authored, { type: 'PRECEDED_BY', strength: 1 })
  );
});

test('maskTemporalLinksInText masks JSON and leaves other text alone', () => {
  assert.equal(
    maskTemporalLinksInText(JSON.stringify(recall(earlier('b')), null, 2)),
    JSON.stringify(recall({ type: 'PRECEDED_BY', strength: 1 }), null, 2)
  );
  assert.equal(maskTemporalLinksInText('Found 1 memories'), 'Found 1 memories');
});
