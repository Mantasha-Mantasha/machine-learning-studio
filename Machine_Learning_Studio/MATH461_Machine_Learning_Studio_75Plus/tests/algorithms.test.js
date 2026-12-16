import test from 'node:test';
import assert from 'node:assert/strict';
import {runClassificationBench, makeClassificationData, stratifiedSplit, classificationMetrics} from '../src/algorithms.js';

test('synthetic teaching dataset is deterministic', () => {
  assert.deepEqual(makeClassificationData(20, 17), makeClassificationData(20, 17));
});

test('stratified split keeps both classes in train and test', () => {
  const {train, test: holdout} = stratifiedSplit(makeClassificationData(100), .25);
  for (const label of [0, 1]) {
    assert.ok(train.some(row => row.y === label));
    assert.ok(holdout.some(row => row.y === label));
  }
});

test('classification metrics match a hand-calculated confusion matrix', () => {
  const m = classificationMetrics([1, 1, 0, 0], [1, 0, 1, 0]);
  assert.equal(m.tp, 1); assert.equal(m.fn, 1); assert.equal(m.fp, 1); assert.equal(m.tn, 1);
  assert.equal(m.accuracy, .5); assert.equal(m.precision, .5); assert.equal(m.recall, .5); assert.equal(m.f1, .5);
});

test('algorithm bench fits four models and evaluates only held-out rows', () => {
  const r = runClassificationBench({k: 5, testFraction: .25});
  assert.equal(r.data.length, 180);
  assert.equal(r.train.length + r.test.length, 180);
  assert.equal(r.results.length, 4);
  for (const model of r.results) {
    assert.equal(model.pred.length, r.test.length);
    assert.ok(Number.isFinite(model.metrics.accuracy));
    assert.ok(model.metrics.accuracy >= 0 && model.metrics.accuracy <= 1);
  }
});
