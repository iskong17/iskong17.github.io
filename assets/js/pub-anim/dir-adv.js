/* Research direction 01, adversarial defense for 3D point clouds (concept figure).
   A chair point cloud is classified correctly; an attack nudges a few points and the prediction flips;
   a defense step pulls those points back and the prediction returns. Click draws a new attack. */
(function () {
  'use strict';
  PubAnim.register('dir-adv', function (host, ctx) {
    var W = 230, H = 144, N = 240, K = 16, PERIOD = 6;
    var CLS = ['chair', 'table', 'sofa'];
    function rng(seed) {
      return function () {
        seed |= 0; seed = seed + 0x6D2B79F5 | 0;
        var t = Math.imul(seed ^ seed >>> 15, 1 | seed);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
      };
    }
    // Chair: seat plate, backrest, four legs.
    var r0 = rng(23), pts = [];
    for (var i = 0; i < N; i++) {
      var u = r0(), a = r0(), b = r0();
      if (u < 0.36) pts.push([a - 0.5, 0, b - 0.5]);
      else if (u < 0.7) pts.push([a - 0.5, b * 0.85, -0.5]);
      else {
        var leg = Math.floor(r0() * 4);
        pts.push([(leg & 1 ? 0.45 : -0.45) + (a - 0.5) * 0.06, -b * 0.75, (leg & 2 ? 0.45 : -0.45) + (r0() - 0.5) * 0.06]);
      }
    }

    var cv = document.createElement('canvas'), g = cv.getContext('2d');
    var hint = document.createElement('span'); hint.className = 'pub-anim-hint';
    host.appendChild(cv); host.appendChild(hint);
    var col = {}, font = 'monospace';
    function theme() {
      ['text', 'text-2', 'muted', 'line', 'bg-2'].forEach(function (k) { col[k] = ctx.color(k) || '#888'; });
      col.acc = ctx.color('st-adv') || ctx.color('red') || '#e3173e';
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

    // Attack: K points get a 3D offset; the prediction moves toward one wrong class.
    var loop = 0, hit, off, target;
    function newAttack() {
      var r = rng(301 + loop * 7919);
      hit = {}; off = {};
      while (Object.keys(hit).length < K) {
        var k = Math.floor(r() * N), th = r() * 6.283, ph = r() * 3.14, m = 0.22 + r() * 0.2;
        hit[k] = 1; off[k] = [Math.sin(ph) * Math.cos(th) * m, Math.cos(ph) * m, Math.sin(ph) * Math.sin(th) * m];
      }
      target = 1 + loop % 2;
    }
    newAttack();

    function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
    function ramp(t, a, b) { var x = clamp((t - a) / (b - a)); return x * x * (3 - 2 * x); }
    function label(txt, x, y, color, align, weight) {
      g.font = (weight || '500') + ' 9px ' + font; g.fillStyle = color; g.textAlign = align || 'left'; g.textBaseline = 'alphabetic';
      g.fillText(txt, x, y);
    }

    var t = 0, last = 0, raf = 0, ang = 0.6;
    function draw() {
      g.clearRect(0, 0, W, H);
      var atk = ramp(t, 1.2, 1.8), def = ramp(t, 3.0, 3.8), shift = atk * (1 - def);
      var flip = ramp(t, 1.6, 2.0) * (1 - ramp(t, 3.5, 3.9));
      // Cloud (rotating about the vertical axis, tilted toward the viewer).
      var cx = 66, cy = 76, s = 44, ca = Math.cos(ang), sa = Math.sin(ang), ct = Math.cos(0.45), st = Math.sin(0.45);
      var later = [];
      for (var i = 0; i < N; i++) {
        var p = pts[i], o = hit[i] ? off[i] : null;
        var x0 = p[0] + (o ? o[0] * shift : 0), y0 = p[1] - 0.05 + (o ? o[1] * shift : 0), z0 = p[2] + (o ? o[2] * shift : 0);
        var x = x0 * ca - z0 * sa, z = x0 * sa + z0 * ca;
        var y2 = y0 * ct - z * st, z2 = y0 * st + z * ct, f = 3 / (3 + z2);
        var sx = cx + x * s * f, sy = cy - y2 * s * f;
        if (o && shift > 0.02) { later.push([sx, sy, shift]); continue; }
        g.globalAlpha = 0.55 + 0.4 * (1 - (z2 + 0.8) / 1.6); g.fillStyle = col.text;
        g.beginPath(); g.arc(sx, sy, 1.1, 0, 6.283); g.fill();
      }
      // Perturbed points on top, in the stage colour.
      g.globalAlpha = 1; g.fillStyle = col.acc;
      later.forEach(function (q) { g.beginPath(); g.arc(q[0], q[1], 1.1 + 0.5 * q[2], 0, 6.283); g.fill(); });
      // Defense: a ring tightens around the cloud while points are pulled back.
      var ring = ramp(t, 2.9, 3.2) * (1 - ramp(t, 3.8, 4.3));
      if (ring > 0) {
        g.globalAlpha = ring * 0.8; g.strokeStyle = col.acc; g.lineWidth = 1; g.setLineDash([3, 3]);
        g.beginPath(); g.arc(cx, cy, 52 - 10 * def, 0, 6.283); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
      }
      // Prediction: three class bars, then the verdict.
      var clean = [0.8, 0.12, 0.08], adv = [0.18, 0.12, 0.08];
      adv[target] = 0.72;
      var pr = clean.map(function (v, c) { return v + (adv[c] - v) * flip; });
      var top = pr.indexOf(Math.max.apply(null, pr)), wrong = top !== 0;
      var BX = 172, BW = 48;
      label('pred', 136, 46, col.muted);
      for (var c = 0; c < 3; c++) {
        var y = 60 + c * 14, on = c === top;
        label(CLS[c], 136, y, on ? (wrong ? col.acc : col.text) : col['text-2']);
        g.fillStyle = col.line; g.fillRect(BX, y - 6, BW, 6);
        g.fillStyle = on ? (wrong ? col.acc : col.text) : col.muted;
        g.fillRect(BX, y - 6, BW * pr[c], 6);
      }
      label('\u2192 ' + CLS[top] + (wrong ? ' \u2717' : ' \u2713'), 136, 112, wrong ? col.acc : col.text, 'left', '600');
      // Phase.
      var phase = t < 1.2 ? 'clean' : t < 2.9 ? 'attack' : 'defense';
      label(phase, 6, 12, phase === 'attack' ? col.acc : col['text-2']);
    }
    function frame(now) {
      var dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
      t += dt; ang += dt * 0.45;
      if (t >= PERIOD) { t = 0; loop++; newAttack(); }
      draw();
      raf = requestAnimationFrame(frame);
    }
    hint.textContent = 'click: new attack';
    host.style.cursor = 'pointer';
    host.addEventListener('click', function () { loop++; newAttack(); t = 0.9; draw(); });
    if (ctx.reduced) t = 2.4;
    draw();
    return {
      start: function () { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
