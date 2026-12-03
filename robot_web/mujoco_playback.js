/* Pure MuJoCo playback clock and hole-to-panel transform. No DOM. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.MujocoPlayback = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  function frameIndexAt(frames, time) {
    if (!frames.length) return 0;
    if (time <= frames[0].t) return 0;
    let low = 0;
    let high = frames.length - 1;
    while (low < high) {
      const mid = (low + high + 1) >> 1;
      if (frames[mid].t <= time + 1e-9) low = mid;
      else high = mid - 1;
    }
    return low;
  }

  function shownFrame(frames, time) {
    return frameIndexAt(frames, time);
  }

  function resumeStart(nowMs, playbackTime, speed) {
    return nowMs - playbackTime * 1000 / speed;
  }

  function clockAt(nowMs, startMs, speed) {
    return Math.max(0, (nowMs - startMs) / 1000 * speed);
  }

  function timeFromSeek(value, max, start, end) {
    if (!(max > 0)) return start;
    return start + (Number(value) / max) * (end - start);
  }

  function normalize(vector) {
    const length = Math.hypot(vector[0], vector[1], vector[2]) || 1;
    return [vector[0] / length, vector[1] / length, vector[2] / length];
  }

  function cross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }

  function toolPoint(link, xyz) {
    return link.slice(0, 3).map(function (row) {
      return row[3] + row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2];
    });
  }

  // Fixed insertion axis, zero swing. Local X is the insertion direction and
  // local Z is world up, matching the page's zero-swing panel. The hole center
  // is the local point [0, 0, -length].
  function panelHingeFromHole(hole, insertionAxis, length) {
    const x = normalize(insertionAxis && insertionAxis.length === 3 ? insertionAxis : [1, 0, 0]);
    const up = Math.abs(x[2]) > 0.9 ? [0, 1, 0] : [0, 0, 1];
    const y = normalize(cross(up, x));
    const z = cross(x, y);
    const origin = [
      hole[0] + length * z[0],
      hole[1] + length * z[1],
      hole[2] + length * z[2],
    ];
    return [
      [x[0], y[0], z[0], origin[0]],
      [x[1], y[1], z[1], origin[1]],
      [x[2], y[2], z[2], origin[2]],
      [0, 0, 0, 1],
    ];
  }

  function drawnHoleCenter(hole, insertionAxis, length) {
    return toolPoint(panelHingeFromHole(hole, insertionAxis, length), [0, 0, -length]);
  }

  return {
    frameIndexAt: frameIndexAt,
    shownFrame: shownFrame,
    resumeStart: resumeStart,
    clockAt: clockAt,
    timeFromSeek: timeFromSeek,
    panelHingeFromHole: panelHingeFromHole,
    toolPoint: toolPoint,
    drawnHoleCenter: drawnHoleCenter,
  };
});
