/* MAMVI: one point cloud -> three masked views (hybrid masking) -> per-view predictions -> consensus ->
   ONE backward pass into the encoder's normalization layers. Click compares with sequential, per-view updates. */
(function () {
  'use strict';
  PubAnim.register('mamvi', function (host, ctx) {
    var W = 230, H = 144, NV = 3, NC = 4, NP = 10;
    function rng(seed) {
      return function () {
        seed |= 0; seed = seed + 0x6D2B79F5 | 0;
        var t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
      };
    }
    // Airplane: fuselage, wings, tail plane, fin.
    var r0 = rng(17), pts = [];
    function add(n, f) { for (var i = 0; i < n; i++) pts.push(f(r0(), r0(), r0())); }
    add(110, function (a, b, c) { var x = a * 2 - 1, rr = 0.11 * (1 - Math.pow(Math.abs(x), 3) * 0.7), th = b * 6.283;
      return [x, rr * Math.sin(th), rr * Math.cos(th)]; });
    add(90, function (a, b) { var z = b * 2 - 1, x = 0.05 - a * 0.3 - Math.abs(z) * 0.35; return [x, 0, z * 0.95]; });
    add(26, function (a, b) { var z = b * 2 - 1; return [-0.78 - a * 0.16 - Math.abs(z) * 0.1, 0.02, z * 0.34]; });
    add(18, function (a, b) { var y = a; return [-0.8 - b * 0.14 - y * 0.12, y * 0.36, 0]; });
    // Patchify: farthest point sampling for centres, nearest centre per point.
    var cent = [0], dmin = pts.map(function () { return 1e9; });
    function d2(p, q) { var x = p[0] - q[0], y = p[1] - q[1], z = p[2] - q[2]; return x * x + y * y + z * z; }
    while (cent.length < NP) {
      var c = pts[cent[cent.length - 1]], best = 0;
      pts.forEach(function (p, i) { dmin[i] = Math.min(dmin[i], d2(p, c)); if (dmin[i] > dmin[best]) best = i; });
      cent.push(best);
    }
    var patch = pts.map(function (p) {
      var b = 0; cent.forEach(function (ci, k) { if (d2(p, pts[ci]) < d2(p, pts[cent[b]])) b = k; }); return b;
    });

    var cv = document.createElement('canvas'), g = cv.getContext('2d');
    var hint = document.createElement('span'); hint.className = 'pub-anim-hint';
    host.appendChild(cv); host.appendChild(hint);
    var col = {}, font = 'monospace', scale = 1;
    function theme() {
      ['text', 'text-2', 'muted', 'line', 'bg-2', 'surface-2', 'red'].forEach(function (k) { col[k] = ctx.color(k) || '#888'; });
      font = ctx.color('font-mono') || 'monospace';
    }
    function size() {
      var w = host.clientWidth || W, dpr = window.devicePixelRatio || 1;
      scale = w / W; cv.width = Math.round(w * dpr); cv.height = Math.round(w * H / W * dpr);
      g.setTransform(cv.width / W, 0, 0, cv.width / W, 0, 0);
    }
    theme(); size();
    ctx.onTheme(function () { theme(); draw(); });
    if (window.ResizeObserver) new ResizeObserver(function () { size(); draw(); }).observe(host);

    // Layout (logical 230x144).
    var IN = { x: 30, y: 66, s: 24 }, VX = 80, VY = [33, 66, 99], VS = 16;
    var ENC = { x: 106, y: 14, w: 7, h: 98 }, HX = 122, CX = 178, CY = 76;
    var seq = false, loop = 0, masks, hists, cons;
    function resample() {
      var r = rng(101 + loop * 7919);
      // Hybrid masking: two fixed ratios + one Beta(2,2) ratio (median of three uniforms).
      var u = [r(), r(), r()].sort(), ratios = [0.3, 0.6, 0.2 + 0.6 * u[1]];
      masks = ratios.map(function (ratio) {
        var order = []; for (var k = 0; k < NP; k++) order.push([r(), k]);
        order.sort(function (a, b) { return a[0] - b[0]; });
        var m = []; order.forEach(function (o, j) { m[o[1]] = j < Math.round(ratio * NP); }); return m;
      });
      hists = masks.map(function () {
        var l = [2.2, 1.1 + r() * 0.9, 0.6 + r() * 0.9, r() * 0.8], s = 0;
        l = l.map(function (v) { v = Math.exp(v + (r() - 0.5) * 0.9); s += v; return v; });
        return l.map(function (v) { return v / s; });
      });
      cons = []; for (var c = 0; c < NC; c++) cons[c] = (hists[0][c] + hists[1][c] + hists[2][c]) / 3;
    }
    resample();

    function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
    function ramp(t, a, b) { var x = clamp((t - a) / (b - a)); return x * x * (3 - 2 * x); }
    function cloud(cx, cy, s, ang, mask, mAlpha, dim) {
      var ca = Math.cos(ang), sa = Math.sin(ang), tilt = 1.0, ct = Math.cos(tilt), st = Math.sin(tilt);
      for (var i = 0; i < pts.length; i++) {
        var p = pts[i], x = p[0] * ca - p[2] * sa, z = p[0] * sa + p[2] * ca, y = p[1];
        var y2 = y * ct - z * st, z2 = y * st + z * ct, f = 3 / (3 + z2);
        var masked = mask && mask[patch[i]];
        g.globalAlpha = dim * (masked ? mAlpha : 0.95);
        g.fillStyle = masked ? col.muted : col.text;
        g.beginPath(); g.arc(cx + x * s * f, cy - y2 * s * f, masked ? 0.8 : 1.15, 0, 6.283); g.fill();
      }
      g.globalAlpha = 1;
    }
    function bars(x, base, h, ws, gap, p, grow, alpha, redTop) {
      var top = p.indexOf(Math.max.apply(null, p));
      for (var c = 0; c < NC; c++) {
        var bh = p[c] * h * grow;
        g.globalAlpha = alpha; g.fillStyle = redTop && c === top ? col.red : col['text-2'];
        g.fillRect(x + c * (ws + gap), base - bh, ws, bh);
      }
      g.globalAlpha = alpha; g.fillStyle = col.line; g.fillRect(x - 1, base, NC * (ws + gap) + 1, 0.8);
      g.globalAlpha = 1;
    }
    function line(pts2, color, w, prog) {
      // Polyline drawn up to fraction prog of its length; returns the tip and last direction.
      var L = 0, i, seg = [];
      for (i = 1; i < pts2.length; i++) { seg.push(Math.hypot(pts2[i][0] - pts2[i - 1][0], pts2[i][1] - pts2[i - 1][1])); L += seg[i - 1]; }
      var left = L * prog, tip = pts2[0], dir = [0, 0];
      g.strokeStyle = color; g.lineWidth = w; g.beginPath(); g.moveTo(tip[0], tip[1]);
      for (i = 1; i < pts2.length && left > 0; i++) {
        var k = Math.min(1, left / seg[i - 1]), a = pts2[i - 1], b = pts2[i];
        tip = [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]; dir = [(b[0] - a[0]) / seg[i - 1], (b[1] - a[1]) / seg[i - 1]];
        g.lineTo(tip[0], tip[1]); left -= seg[i - 1];
      }
      g.stroke();
      return { tip: tip, dir: dir };
    }
    function arrow(pts2, prog) {
      if (prog <= 0) return;
      var r = line(pts2, col.red, 1.3, prog), t = r.tip, d = r.dir, n = [-d[1], d[0]];
      g.fillStyle = col.red; g.beginPath(); g.moveTo(t[0] + d[0] * 2, t[1] + d[1] * 2);
      g.lineTo(t[0] - d[0] * 3 + n[0] * 2.6, t[1] - d[1] * 3 + n[1] * 2.6);
      g.lineTo(t[0] - d[0] * 3 - n[0] * 2.6, t[1] - d[1] * 3 - n[1] * 2.6); g.fill();
    }
    function label(txt, x, y, color, align) {
      g.font = '500 9px ' + font; g.fillStyle = color; g.textAlign = align || 'left'; g.textBaseline = 'alphabetic';
      g.fillText(txt, x, y);
    }

    var t = 0, last = 0, raf = 0, ang = 0.7;
    function period() { return seq ? 8 : 6.4; }
    function draw() {
      g.clearRect(0, 0, W, H);
      var i, mA, enterA = ramp(t, 0, 0.6);
      mA = 1 - 0.85 * enterA;
      // Forward wiring (faint).
      g.strokeStyle = col.line; g.lineWidth = 1; g.beginPath();
      for (i = 0; i < NV; i++) {
        g.moveTo(IN.x + 22, IN.y); g.lineTo(VX - 20, VY[i]);
        g.moveTo(VX + 19, VY[i]); g.lineTo(ENC.x, VY[i]);
        g.moveTo(ENC.x + ENC.w, VY[i]); g.lineTo(HX - 3, VY[i]);
        if (!seq) { g.moveTo(HX + 30, VY[i]); g.lineTo(CX - 4, CY - 14); }
      }
      g.stroke();
      cloud(IN.x, IN.y, IN.s, ang, null, 1, 1);
      // Views, encoder flash and per-view predictions.
      var flash = 0, active = -1;
      if (seq) {
        active = Math.min(NV - 1, Math.floor(t / 2.4));
        for (i = 0; i < NV; i++) {
          var b0 = i * 2.4, on = t >= b0;
          var dim = i === active ? 1 : (on ? 0.55 : 0.3);
          cloud(VX, VY[i], VS, ang, masks[i], mA, dim);
          bars(HX, VY[i] + 8, 22, 5, 2, hists[i], ramp(t, b0 + 0.5, b0 + 1.1), dim, true);
          arrow([[HX + 26, VY[i] + 12], [ENC.x + ENC.w + 2, VY[i] + 12]], ramp(t, b0 + 1.2, b0 + 1.7));
          flash = Math.max(flash, ramp(t, b0 + 1.6, b0 + 1.75) * (1 - ramp(t, b0 + 1.9, b0 + 2.4)));
        }
      } else {
        for (i = 0; i < NV; i++) {
          cloud(VX, VY[i], VS, ang, masks[i], mA, 1);
          bars(HX, VY[i] + 8, 22, 5, 2, hists[i], ramp(t, 0.8, 1.6) * (1 - ramp(t, 5.6, 6.3)), 1, false);
        }
        bars(CX - 4, CY + 14, 40, 8, 3, cons, ramp(t, 1.8, 2.6) * (1 - ramp(t, 5.6, 6.3)), 1, true);
        arrow([[CX + 18, CY + 20], [CX + 18, 124], [ENC.x + ENC.w / 2, 124], [ENC.x + ENC.w / 2, ENC.y + ENC.h + 3]],
          ramp(t, 2.8, 3.9) * (1 - ramp(t, 5.6, 6.0)));
        flash = ramp(t, 3.8, 3.95) * (1 - ramp(t, 4.2, 5.2));
      }
      // Frozen encoder; its normalization layers take the update (red flash).
      g.fillStyle = col['surface-2']; g.strokeStyle = col.muted; g.lineWidth = 0.8;
      g.beginPath(); g.rect(ENC.x, ENC.y, ENC.w, ENC.h); g.fill(); g.stroke();
      g.globalAlpha = flash; g.fillStyle = col.red; g.fillRect(ENC.x, ENC.y, ENC.w, ENC.h); g.globalAlpha = 1;
      label('masked views', VX - 22, 9, col.muted);
      if (!seq) label('consensus', CX + 14, CY - 34, col.muted, 'center');
      label(seq ? '3 backward' : '1 backward', 4, 138, col.red);
    }
    function frame(now) {
      var dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
      t += dt; ang += dt * 0.5;
      if (t >= period()) { t = 0; loop++; resample(); }
      draw();
      raf = requestAnimationFrame(frame);
    }
    function setHint() { hint.textContent = seq ? 'click: unified' : 'click: sequential'; }
    host.style.cursor = 'pointer';
    host.addEventListener('click', function () { seq = !seq; t = 0; setHint(); draw(); });
    setHint();
    if (ctx.reduced) t = 4.6;
    draw();
    return {
      start: function () { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
