/* Research direction: physical AI test-time adaptation (concept figure).
   A robot arm and an object on a table. The scene shifts (the light dims, the object is moved, or a new object
   replaces it) and the arm's reach misses. Its own unlabeled attempt feeds a circular TTA arrow that adapts the
   policy, and the next reach grasps and lifts the object. Click picks the next shift. */
(function () {
  'use strict';
  PubAnim.register('dir-phys', function (host, ctx) {
    var W = 230, H = 144, PERIOD = 7.4, TY = 108, BX = 40, BY = 102, L1 = 50, L2 = 48, RX = 196, RY = 42;
    var KINDS = ['dim light', 'moved', 'new object'];
    var REST = [84, 48];
    // Per shift: object x after the shift, where the shifted policy reaches (miss), where it reaches after TTA.
    var SC = [
      { ox: 132, miss: [112, 88], hit: [132, 88] },
      { ox: 100, miss: [132, 88], hit: [100, 88] },
      { ox: 132, miss: [132, 66], hit: [132, 92] }
    ];

    var cv = document.createElement('canvas'), g = cv.getContext('2d');
    var hint = document.createElement('span'); hint.className = 'pub-anim-hint';
    host.appendChild(cv); host.appendChild(hint);
    var col = {}, font = 'monospace';
    function theme() {
      ['text', 'text-2', 'muted', 'line', 'bg-2'].forEach(function (k) { col[k] = ctx.color(k) || '#888'; });
      col.acc = ctx.color('st-phys') || ctx.color('red') || '#e3173e';
      font = ctx.color('font-mono') || 'monospace';
    }
    function size() {
      var w = host.clientWidth || W, dpr = window.devicePixelRatio || 1;
      cv.width = Math.round(w * dpr); cv.height = Math.round(w * H / W * dpr);
      g.setTransform(cv.width / W, 0, 0, cv.width / W, 0, 0);
    }
    theme(); size();
    ctx.onTheme(function () { theme(); draw(); });
    if (window.ResizeObserver) new ResizeObserver(function () { size(); draw(); }).observe(host);

    function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
    function ramp(t, a, b) { var x = clamp((t - a) / (b - a)); return x * x * (3 - 2 * x); }
    function mix(a, b, k) { return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]; }
    function label(txt, x, y, color, align, weight, px) {
      g.font = (weight || '500') + ' ' + (px || 9) + 'px ' + font; g.fillStyle = color; g.textAlign = align || 'left'; g.textBaseline = 'alphabetic';
      g.fillText(txt, x, y);
    }
    function ik(tx, ty) {
      var dx = tx - BX, dy = ty - BY, d = Math.min(L1 + L2 - 0.01, Math.hypot(dx, dy));
      var a2 = Math.acos((d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2));
      return [Math.atan2(dy, dx) - Math.atan2(L2 * Math.sin(a2), L1 + L2 * Math.cos(a2)), a2];
    }

    function lamp(on) {
      var x = 132;
      if (on > 0) {   // light cone
        g.globalAlpha = 0.07 * on; g.fillStyle = col.text;
        g.beginPath(); g.moveTo(126, 22); g.lineTo(138, 22); g.lineTo(160, TY); g.lineTo(104, TY); g.fill(); g.globalAlpha = 1;
      }
      g.fillStyle = col.line; g.fillRect(x - 0.4, 0, 0.8, 16);
      g.fillStyle = on > 0.5 ? col['text-2'] : col.muted;
      g.beginPath(); g.moveTo(x - 3, 16); g.lineTo(x + 3, 16); g.lineTo(x + 7, 22); g.lineTo(x - 7, 22); g.fill();
    }
    function object(x, lift, shape, a) {
      g.globalAlpha = a; g.fillStyle = col['text-2'];
      if (shape === 0) g.fillRect(x - 8, TY - 14 - lift, 16, 14);
      else { g.beginPath(); g.arc(x, TY - 6 - lift, 6, 0, 6.283); g.fill(); }
      g.globalAlpha = 1;
    }
    function arm(w, half) {
      var q = ik(w[0], w[1] - 6), ex = BX + L1 * Math.cos(q[0]), ey = BY + L1 * Math.sin(q[0]);
      var hx = ex + L2 * Math.cos(q[0] + q[1]), hy = ey + L2 * Math.sin(q[0] + q[1]);
      g.fillStyle = col.text; g.fillRect(BX - 9, BY + 1, 18, TY - BY - 1);
      g.strokeStyle = col.text; g.lineCap = 'round'; g.lineWidth = 3;
      g.beginPath(); g.moveTo(BX, BY); g.lineTo(ex, ey); g.lineTo(hx, hy); g.lineTo(w[0], w[1]); g.stroke();
      g.lineWidth = 1.8; g.beginPath();   // gripper: bar + two fingers hanging down
      g.moveTo(w[0] - half, w[1]); g.lineTo(w[0] + half, w[1]);
      g.moveTo(w[0] - half, w[1]); g.lineTo(w[0] - half, w[1] + 11);
      g.moveTo(w[0] + half, w[1]); g.lineTo(w[0] + half, w[1] + 11);
      g.stroke(); g.lineCap = 'butt';
      [[BX, BY], [ex, ey]].forEach(function (p) { g.fillStyle = col.text; g.beginPath(); g.arc(p[0], p[1], 2.6, 0, 6.283); g.fill(); });
    }
    function ring(rot, on) {
      var R = 14, a1 = rot + 4.6;
      g.strokeStyle = on ? col.acc : col.muted; g.globalAlpha = on ? 1 : 0.45; g.lineWidth = 1.5;
      g.beginPath(); g.arc(RX, RY, R, rot, a1); g.stroke();
      var hx = RX + R * Math.cos(a1), hy = RY + R * Math.sin(a1), tx = -Math.sin(a1), ty = Math.cos(a1), nx = Math.cos(a1), ny = Math.sin(a1);
      g.fillStyle = g.strokeStyle; g.beginPath(); g.moveTo(hx + tx * 3.5, hy + ty * 3.5);
      g.lineTo(hx - tx * 3 + nx * 3.5, hy - ty * 3 + ny * 3.5); g.lineTo(hx - tx * 3 - nx * 3.5, hy - ty * 3 - ny * 3.5); g.fill();
      g.globalAlpha = 1;
      label('TTA', RX, RY + 3.5, on ? col.acc : col.muted, 'center', '700', 9);
    }

    var kind = 0, t = 0, last = 0, raf = 0, rot = 0;
    function draw() {
      g.clearRect(0, 0, W, H);
      var S = SC[kind], s = ramp(t, 0.5, 1.1);
      var reach1 = ramp(t, 1.2, 2.0), close1 = ramp(t, 2.0, 2.3), back = ramp(t, 2.7, 3.3);
      var reach2 = ramp(t, 4.5, 5.3), close2 = ramp(t, 5.3, 5.6), lift = ramp(t, 5.6, 6.1) * 10;
      var on = t > 3.1 && t < 4.5, fly = ramp(t, 2.5, 3.2);
      var ox = kind === 1 ? 132 + (S.ox - 132) * s : S.ox, shape = kind === 2 && s > 0.5 ? 1 : 0;
      var objHalf = shape ? 6 : 8, objA = kind === 2 ? Math.abs(s - 0.5) * 2 : 1;
      // Wrist path: rest -> miss -> rest -> hit (-> lift).
      var w = t < 2.7 ? mix(REST, S.miss, reach1) : t < 4.5 ? mix(S.miss, REST, back) : mix(REST, S.hit, reach2);
      if (t >= 5.6) w = [w[0], w[1] - lift];
      var half = t < 2.7 ? 11 - 9 * close1 : t < 4.5 ? 2 + 9 * back : 11 - (11 - objHalf - 1.5) * close2;

      lamp(kind === 0 ? 1 - s : 1);
      g.fillStyle = col.line; g.fillRect(8, TY, 214, 1);
      object(ox, t >= 5.6 ? lift : 0, shape, objA);
      arm(w, half);
      if (kind === 0 && s > 0) { g.globalAlpha = 0.32 * s; g.fillStyle = '#000'; g.fillRect(0, 0, W, H); g.globalAlpha = 1; }

      // The failed attempt (its own unlabeled experience) flies into the TTA arrow.
      if (fly > 0 && fly < 1) {
        var p0 = [S.miss[0] + 18, S.miss[1] - 7], c = [RX - 6, S.miss[1] - 8], p1 = [RX - 10, RY + 12], u = fly;
        g.setLineDash([2, 2]); g.strokeStyle = col.acc; g.globalAlpha = 0.6; g.lineWidth = 1;
        g.beginPath(); g.moveTo(p0[0], p0[1]); g.quadraticCurveTo(c[0], c[1], p1[0], p1[1]); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
        var bx = (1 - u) * (1 - u) * p0[0] + 2 * u * (1 - u) * c[0] + u * u * p1[0], by = (1 - u) * (1 - u) * p0[1] + 2 * u * (1 - u) * c[1] + u * u * p1[1];
        g.fillStyle = col.acc; g.beginPath(); g.arc(bx, by, 2.2, 0, 6.283); g.fill();
      }
      ring(rot, on);
      if (t > 2.2 && t < 3.6) label('\u2717', S.miss[0] + 14, S.miss[1] + 6, col.acc, 'left', '700', 13);
      if (t > 5.5) label('\u2713', w[0] + 14, w[1] + 6, col.text, 'left', '700', 13);
      var phase = t < 0.5 ? 'clean' : t < 3.1 ? KINDS[kind] : t < 4.5 ? 'TTA' : 'adapted';
      label(phase, 6, 12, phase === 'TTA' ? col.acc : col['text-2']);
    }
    function frame(now) {
      var dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
      t += dt;
      if (t > 3.1 && t < 4.5) rot += dt * 4;
      if (t >= PERIOD) t = 0;
      draw();
      raf = requestAnimationFrame(frame);
    }
    hint.textContent = 'click: new shift';
    host.style.cursor = 'pointer';
    host.addEventListener('click', function () { kind = (kind + 1) % 3; t = 0; draw(); });
    if (ctx.reduced) t = 6.4;
    draw();
    return {
      start: function () { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
