const assert = require("assert");
const path = require("path");
const playback = require(path.join(__dirname, "..", "robot_web", "mujoco_playback.js"));

const hole = [0.65, -0.10000026938072638, 0.49];
const frames = [
  {t: 0, task_state: "sync", hole: [0.65, -0.1, 0.48], effective_depth_m: 0, insertion_axis: [1, 0, 0]},
  {t: 1.32, task_state: "retreat", hole: [0.65, -0.1, 0.49], effective_depth_m: 0, insertion_axis: [1, 0, 0]},
  {t: 1.334, task_state: "failed", hole: hole, effective_depth_m: 0, insertion_axis: [1, 0, 0]},
  {t: 1.36, task_state: "failed", hole: hole, effective_depth_m: 0, insertion_axis: [1, 0, 0]},
];

assert.strictEqual(playback.frameIndexAt(frames, 1.334), 2);
assert.strictEqual(playback.shownFrame(frames, 1.334, "station"), playback.shownFrame(frames, 1.334, "line"));
assert.notStrictEqual(playback.frameIndexAt(frames, 1.334), playback.frameIndexAt(frames, 1.32));

const start = playback.resumeStart(5000, 1.334, 2);
assert.ok(Math.abs(playback.clockAt(5000, start, 2) - 1.334) < 1e-9);
assert.ok(Math.abs(playback.clockAt(5500, start, 2) - 2.334) < 1e-9);

const scrub = playback.timeFromSeek(533600, 1000000, 0, 2.5);
assert.ok(Math.abs(scrub - 1.334) < 1e-9);
assert.strictEqual(playback.frameIndexAt(frames, scrub), 2);
assert.strictEqual(frames[playback.frameIndexAt(frames, scrub)].task_state, "failed");
assert.strictEqual(frames[playback.frameIndexAt(frames, scrub)].effective_depth_m, 0);

const drawn = playback.drawnHoleCenter(hole, [1, 0, 0], 0.155);
drawn.forEach((value, index) => assert.ok(Math.abs(value - hole[index]) < 1e-9, drawn));

if (process.argv[2]) {
  const payload = require(process.argv[2]);
  const recorded = payload.frames.find((frame) => Math.abs(frame.t - 1.334) < 1e-9);
  assert.ok(recorded, "missing 1.334 s frame");
  assert.strictEqual(recorded.task_state, "failed");
  assert.strictEqual(recorded.effective_depth_m, 0);
  const fromFile = playback.drawnHoleCenter(recorded.hole, recorded.insertion_axis, 0.155);
  fromFile.forEach((value, index) => assert.ok(Math.abs(value - recorded.hole[index]) < 1e-6));
  assert.ok(Math.abs(fromFile[0] - 0.65) < 1e-6);
  assert.ok(Math.abs(fromFile[1] + 0.1) < 1e-4);
  assert.ok(Math.abs(fromFile[2] - 0.49) < 1e-6);
  assert.strictEqual(playback.shownFrame(payload.frames, 1.334, "station"), playback.shownFrame(payload.frames, 1.334, "line"));
}

console.log("mujoco playback checks passed");
