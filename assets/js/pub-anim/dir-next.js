/* Research direction "Next": test-time adaptation beyond vision (concept figure).
   Three domains side by side: speech (ASR), physical AI (robot arm), medical (scan slice). In turn, each one's
   input shifts and its output goes wrong; one shared circular TTA arrow moves over, spins, and the output
   recovers (the robot re-reaches the moved object). Hover pauses on a domain. */
(function () {
  'use strict';
  PubAnim.register('dir-next', function (host, ctx) {
    var W = 230, H = 144, DUR = 2.8, CY = 62, CXS = [40, 115, 190], NAMES = ['ASR', 'robot', 'medical'];
    function rng(seed) {
      return function () {
        seed |= 0; seed = seed + 0x6D2B79F5 | 0;
        var t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
      };
    }
    var r0 = rng(7), jit = [], speck = [];
    for (var i = 0; i < 60; i++) jit.push(r0() * 2 - 1);
    for (i = 0; i < 45; i++) { var a = r0() * 6.283, rr = Math.sqrt(r0()); speck.push([Math.cos(a) * rr * 20, Math.sin(a) * rr * 15, r0()]); }

    var cv = document.createElement('canvas'), g = cv.getContext('2d');
    var hint = document.createElement('span'); hint.className = 'pub-anim-hint';
    host.appendChild(cv); host.appendChild(hint);
    var col = {}, font = 'monospace';
    function theme() {
      ['text', 'text-2', 'muted', 'line', 'bg-2'].forEach(function (k) { col[k] = ctx.color(k) || '#888'; });
      col.acc = ctx.color('st-next') || ctx.color('red') || '#e3173e';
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
    function label(txt, x, y, color, align, weight) {
      g.font = (weight || '500') + ' 9px ' + font; g.fillStyle = color; g.textAlign = align || 'left'; g.textBaseline = 'alphabetic';
      g.fillText(txt, x, y);
    }

    // Glyphs: s = input shift (0..1), fix = adaptation progress (0..1), c = ink colour.
    function speech(cx, s, c) {
      g.strokeStyle = c; g.lineWidth = 1.1; g.beginPath();
      for (var k = 0; k <= 52; k++) {
        var u = k / 52, env = Math.exp(-Math.pow((u - 0.3) / 0.13, 2)) + 0.8 * Math.exp(-Math.pow((u - 0.7) / 0.11, 2));
        var y = CY + Math.sin(k * 1.9) * 15 * env + jit[k] * s * 6;
        if (k === 0) g.moveTo(cx - 26, y); else g.lineTo(cx - 26 + u * 52, y);
      }
      g.stroke();
    }
    function ik(bx, by, tx, ty, L1, L2) {
      var dx = tx - bx, dy = ty - by, d = Math.min(L1 + L2 - 0.01, Math.hypot(dx, dy));
      var a2 = Math.acos((d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2));
      var a1 = Math.atan2(dy, dx) - Math.atan2(L2 * Math.sin(a2), L1 + L2 * Math.cos(a2));
      return [a1, a2];
    }
    function robot(cx, s, fix, c) {
      var bx = cx - 12, by = CY + 20, L1 = 20, L2 = 18;
      var o0 = [cx + 14, CY + 17], o1 = [cx + 10, CY - 4];          // object: clean / shifted position
      var ox = o0[0] + (o1[0] - o0[0]) * s, oy = o0[1] + (o1[1] - o0[1]) * s;
      var q0 = ik(bx, by, o0[0], o0[1] - 4, L1, L2), q1 = ik(bx, by, o1[0], o1[1] - 4, L1, L2), k = s * fix;
      var q = [q0[0] + (q1[0] - q0[0]) * k, q0[1] + (q1[1] - q0[1]) * k];
      var ex = bx + L1 * Math.cos(q[0]), ey = by + L1 * Math.sin(q[0]);
      var hx = ex + L2 * Math.cos(q[0] + q[1]), hy = ey + L2 * Math.sin(q[0] + q[1]);
      g.fillStyle = col.line; g.fillRect(cx - 26, CY + 24, 52, 0.8);
      g.fillStyle = c; g.fillRect(bx - 6, by, 12, 4);
      g.strokeStyle = c; g.lineWidth = 2.2; g.lineCap = 'round';
      g.beginPath(); g.moveTo(bx, by); g.lineTo(ex, ey); g.lineTo(hx, hy); g.stroke();
      g.lineWidth = 1.3; g.beginPath(); g.moveTo(hx - 3, hy); g.lineTo(hx - 3, hy + 3.5); g.moveTo(hx + 3, hy); g.lineTo(hx + 3, hy + 3.5);
      g.moveTo(hx - 3, hy); g.lineTo(hx + 3, hy); g.stroke(); g.lineCap = 'butt';
      g.fillStyle = col['text-2']; g.fillRect(ox - 3, oy - 3, 6, 6);
      [[bx, by], [ex, ey]].forEach(function (p) { g.fillStyle = c; g.beginPath(); g.arc(p[0], p[1], 2, 0, 6.283); g.fill(); });
    }
    function scan(cx, s, c) {
      g.save(); g.beginPath(); g.ellipse(cx, CY, 24, 18, 0, 0, 6.283); g.clip();
      g.globalAlpha = 0.25 + 0.45 * s; g.fillStyle = col.muted; g.fillRect(cx - 25, CY - 19, 50, 38); g.globalAlpha = 1;
      g.fillStyle = col['text-2']; g.globalAlpha = 0.55;
      g.beginPath(); g.ellipse(cx - 9, CY - 1, 7, 10, 0.15, 0, 6.283); g.ellipse(cx + 9, CY - 1, 7, 10, -0.15, 0, 6.283); g.fill();
      g.globalAlpha = 1; g.fillStyle = c; g.beginPath(); g.arc(cx + 10, CY + 3, 2.4, 0, 6.283); g.fill();   // lesion
      g.fillStyle = col.text;
      speck.forEach(function (p) { if (p[2] < s) { g.globalAlpha = 0.6; g.fillRect(cx + p[0], CY + p[1], 1.2, 1.2); } });
      g.globalAlpha = 1; g.restore();
      g.strokeStyle = c; g.lineWidth = 1.1; g.beginPath(); g.ellipse(cx, CY, 24, 18, 0, 0, 6.283); g.stroke();
      g.fillStyle = c; g.fillRect(cx - 1, CY - 15, 2, 4);   // spine
    }
    function tta(x, rot, on) {
      var R = 32, a0 = rot, a1 = rot + 4.6;
      g.strokeStyle = on ? col.acc : col.muted; g.globalAlpha = on ? 1 : 0.4; g.lineWidth = 1.3;
      g.beginPath(); g.arc(x, CY, R, a0, a1); g.stroke();
      var hx = x + R * Math.cos(a1), hy = CY + R * Math.sin(a1), tx = -Math.sin(a1), ty = Math.cos(a1), nx = Math.cos(a1), ny = Math.sin(a1);
      g.fillStyle = g.strokeStyle; g.beginPath(); g.moveTo(hx + tx * 3, hy + ty * 3);
      g.lineTo(hx - tx * 3 + nx * 3, hy - ty * 3 + ny * 3); g.lineTo(hx - tx * 3 - nx * 3, hy - ty * 3 - ny * 3); g.fill();
      g.globalAlpha = 1;
    }

    var t = 0, last = 0, raf = 0, act = 0, prev = 0, hov = -1, rot = 0;
    function draw() {
      g.clearRect(0, 0, W, H);
      var s = ramp(t, 0.3, 0.8), on = ramp(t, 0.9, 1.1) * (1 - ramp(t, 2.3, 2.6)), fix = ramp(t, 1.2, 2.1);
      var back = 1 - ramp(t, 0, 0.4);   // previous domain relaxes back to clean
      for (var d = 0; d < 3; d++) {
        var cx = CXS[d], isA = d === act, sd = isA ? s : d === prev ? back : 0, c = isA ? col.text : col.muted;
        g.globalAlpha = 1;
        if (d === 0) speech(cx, sd, c); else if (d === 1) robot(cx, sd, isA ? fix : 1, c); else scan(cx, sd, c);
        var mark = '';
        if (isA && s > 0.5) mark = fix > 0.6 ? ' \u2713' : ' \u2717';
        label(NAMES[d] + mark, cx, 112, isA ? (mark === ' \u2717' ? col.acc : col.text) : col['text-2'], 'center', isA ? '600' : '500');
      }
      // Shared TTA arrow: slides over from the previous domain, then spins while adapting.
      var mv = ramp(t, 0, 0.8), ax = CXS[prev] + (CXS[act] - CXS[prev]) * mv;
      if (prev === act) ax = CXS[act];
      tta(ax, rot, on > 0.5);
      if (on > 0.5) label('TTA', ax, CY - 36, col.acc, 'center', '600');
      var phase = t < 0.3 ? 'clean' : t < 0.9 ? 'shift' : t < 2.2 ? 'TTA' : 'adapted';
      label(phase, 6, 12, phase === 'TTA' ? col.acc : col['text-2']);
    }
    function frame(now) {
      var dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
      t += dt;
      if (t > 0.9 && t < 2.3) rot += dt * 4;
      if (t >= DUR) { t = 0; prev = act; act = hov >= 0 ? hov : (act + 1) % 3; }
      draw();
      raf = requestAnimationFrame(frame);
    }
    hint.textContent = 'hover: pause';
    host.addEventListener('mousemove', function (e) {
      var b = host.getBoundingClientRect(), d = Math.max(0, Math.min(2, Math.floor((e.clientX - b.left) / b.width * 3)));
      if (d !== hov) { hov = d; if (d !== act) { prev = act; act = d; t = 0; } }
    });
    host.addEventListener('mouseleave', function () { hov = -1; });
    if (ctx.reduced) { act = 1; prev = 1; t = 2.2; rot = 2; }
    draw();
    return {
      start: function () { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
