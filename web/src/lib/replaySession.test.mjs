import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import {
  BASE_FRAME_INTERVAL_MS,
  createReplayController,
  parseReplayBundle,
} from './replaySession.ts';
import { INITIAL_PLANS } from '../data/terminalData.ts';

function makeValidSnapshot(sequence) {
  const ts = `2026-11-20T09:30:0${sequence}-05:00`;
  return {
    schemaVersion: 1,
    streamId: 'test-stream',
    sequence,
    sessionDate: '2026-11-20',
    generatedAt: ts,
    coreInstanceId: 'core-1',
    health: {
      status: 'live',
      reasons: [],
      coreHeartbeatAt: ts,
      quoteSyncAt: ts,
      accountSyncAt: ts,
      marketSession: 'regular',
    },
    buyStatus: { status: 'clear', reason: 'NORMAL', blockedSymbols: [] },
    orders: [],
    issues: [],
    mode: 'NORMAL',
    nlv: 1000000,
    nlvRetText: '+0.00% ($0)',
    dayPnl: 0,
    dayPnlPct: 0,
    grossExposurePct: 0,
    deployedUsd: 0,
    cashUsd: 1000000,
    regime: [],
    plans: INITIAL_PLANS.slice(0, 1),
    logs: [],
    executions: [],
    series5d: null,
    series1d: null,
  };
}

function fakeRuntime() {
  let nextId = 1;
  const tasks = new Map();
  return {
    tasks,
    runtime: {
      schedule(cb, delay) {
        const id = nextId++;
        tasks.set(id, { cb, delay });
        return id;
      },
      cancel(id) {
        tasks.delete(id);
      },
    },
    fireNext() {
      const first = tasks.entries().next();
      if (first.done) return false;
      const [id, task] = first.value;
      tasks.delete(id);
      task.cb();
      return true;
    },
  };
}

test('parseReplayBundle rejects malformed bundles and accepts valid bundles', () => {
  assert.equal(parseReplayBundle(null), null);
  assert.equal(parseReplayBundle({ schemaVersion: 2 }), null);
  assert.equal(
    parseReplayBundle({
      schemaVersion: 1,
      sessionId: 's1',
      title: 'T',
      sessionDate: '2026-11-20',
      description: 'D',
      frames: [],
    }),
    null,
  );
  assert.equal(
    parseReplayBundle({
      schemaVersion: 1,
      sessionId: 's1',
      title: 'T',
      sessionDate: 'bad-date',
      description: 'D',
      frames: [{ caption: 'Step 1', snapshot: makeValidSnapshot(1) }],
    }),
    null,
  );
  const valid = parseReplayBundle({
    schemaVersion: 1,
    sessionId: 's1',
    title: 'T',
    sessionDate: '2026-11-20',
    description: 'D',
    frames: [{ caption: 'Step 1', highlight: 'L2', snapshot: makeValidSnapshot(1) }],
  });
  assert.ok(valid);
  assert.equal(valid.frames.length, 1);
});

test('public/replay/session.json conforms to ReplayBundle and TerminalSnapshot schema', () => {
  const filePath = path.resolve(import.meta.dirname, '../../public/replay/session.json');
  const raw = JSON.parse(fs.readFileSync(filePath, 'utf8'));
  const bundle = parseReplayBundle(raw);
  assert.ok(bundle, 'session.json must pass parseReplayBundle validation');
  assert.equal(bundle.frames.length, 10);
  for (let i = 0; i < bundle.frames.length; i++) {
    assert.equal(bundle.frames[i].snapshot.sequence, i + 1);
    if (i > 0) {
      assert.ok(
        Date.parse(bundle.frames[i].snapshot.generatedAt) >
          Date.parse(bundle.frames[i - 1].snapshot.generatedAt),
        'frame timestamps must strictly increase',
      );
    }
  }
  const msftEntry = bundle.frames.find((f) => f.highlight === 'RISK CLAMP');
  const minHoldVeto = bundle.frames.find((f) => f.highlight === 'VETO');
  assert.ok(msftEntry && minHoldVeto);
  const deltaMin =
    (Date.parse(minHoldVeto.snapshot.generatedAt) - Date.parse(msftEntry.snapshot.generatedAt)) / 60_000;
  assert.ok(deltaMin > 0 && deltaMin < 20, `expected VETO within 20m min-hold window, got ${deltaMin}m`);
});

test('createReplayController handles play, pause, seek, step, speed, and destroy deterministically', () => {
  const bundle = parseReplayBundle({
    schemaVersion: 1,
    sessionId: 's1',
    title: 'T',
    sessionDate: '2026-11-20',
    description: 'D',
    frames: [
      { caption: 'Frame 1', snapshot: makeValidSnapshot(1) },
      { caption: 'Frame 2', snapshot: makeValidSnapshot(2) },
      { caption: 'Frame 3', snapshot: makeValidSnapshot(3) },
    ],
  });
  assert.ok(bundle);

  const fake = fakeRuntime();
  const seen = [];
  const ctrl = createReplayController(bundle, (state) => seen.push(state), fake.runtime);

  ctrl.play();
  assert.equal(seen.at(-1).playing, true);
  assert.equal(seen.at(-1).index, 0);
  assert.equal([...fake.tasks.values()][0].delay, BASE_FRAME_INTERVAL_MS);

  ctrl.setSpeed(4);
  assert.equal([...fake.tasks.values()][0].delay, BASE_FRAME_INTERVAL_MS / 4);

  assert.equal(fake.fireNext(), true);
  assert.equal(seen.at(-1).index, 1);
  assert.equal(seen.at(-1).playing, true);

  assert.equal(fake.fireNext(), true);
  assert.equal(seen.at(-1).index, 2);
  assert.equal(seen.at(-1).playing, false);
  assert.equal(fake.tasks.size, 0);

  // Calling play() at the end restarts from index 0
  ctrl.play();
  assert.equal(seen.at(-1).index, 0);
  assert.equal(seen.at(-1).playing, true);

  ctrl.pause();
  assert.equal(seen.at(-1).playing, false);
  assert.equal(fake.tasks.size, 0);

  ctrl.seek(99);
  assert.equal(seen.at(-1).index, 2);
  ctrl.step(-1);
  assert.equal(seen.at(-1).index, 1);
  ctrl.step(-99);
  assert.equal(seen.at(-1).index, 0);

  ctrl.seek(NaN);
  assert.equal(seen.at(-1).index, 0);

  ctrl.play();
  assert.equal(fake.tasks.size, 1);
  ctrl.destroy();
  assert.equal(fake.tasks.size, 0);
});

test('createReplayController handles 1-frame bundles and initial index/speed options', () => {
  const single = parseReplayBundle({
    schemaVersion: 1,
    sessionId: 'single',
    title: 'Single',
    sessionDate: '2026-11-20',
    description: 'Single frame',
    frames: [{ caption: 'Only frame', snapshot: makeValidSnapshot(1) }],
  });
  assert.ok(single);

  const fake = fakeRuntime();
  const seen = [];
  const ctrl = createReplayController(single, (state) => seen.push(state), fake.runtime);
  ctrl.play();
  assert.equal(seen.at(-1).playing, false);
  assert.equal(fake.tasks.size, 0);

  const multi = parseReplayBundle({
    schemaVersion: 1,
    sessionId: 'multi',
    title: 'Multi',
    sessionDate: '2026-11-20',
    description: 'Multi frame',
    frames: [
      { caption: 'F1', snapshot: makeValidSnapshot(1) },
      { caption: 'F2', snapshot: makeValidSnapshot(2) },
      { caption: 'F3', snapshot: makeValidSnapshot(3) },
    ],
  });
  assert.ok(multi);
  const restoredSeen = [];
  const restored = createReplayController(
    multi,
    (state) => restoredSeen.push(state),
    fake.runtime,
    { index: 2, speed: 4 },
  );
  restored.seek(2);
  assert.equal(restoredSeen.length, 1);
  assert.equal(restoredSeen[0].index, 2);
  assert.equal(restoredSeen[0].speed, 4);
});
