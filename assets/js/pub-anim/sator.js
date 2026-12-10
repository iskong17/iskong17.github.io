/* SATOR: score each token, split the sorted scores with Otsu (one threshold per sample, no purge-size search),
   then route: use the pruned prediction only if H(pruned)/rho < H(orig). Click draws a new corrupted sample. */
(function () {
  'use strict';
  PubAnim.register('sator', function (host, ctx) {
    var NS = 'http://www.w3.org/2000/svg', M = 16, LOOP = 7000, BX = 128, BW = 6, BASE = 64;
    var svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '0 0 230 144');
    host.appendChild(svg);
    var hint = document.createElement('span');
    hint.className = 'pub-anim-hint';
    hint.textContent = 'click: new sample';
    host.appendChild(hint);
    host.style.cursor = 'pointer';

    function el(tag, a, parent) {
      var e = document.createElementNS(NS, tag);
      for (var k in a) e.setAttribute(k, a[k]);
      (parent || svg).appendChild(e);
      return e;
    }
    function rng(s) {
      return function () {
        s = s + 0x6D2B79F5 | 0;
        var t = Math.imul(s ^ s >>> 15, 1 | s);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
      };
    }
    function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
    function ease(v) { v = clamp(v); return v * v * (3 - 2 * v); }

    function airplane(r, P) {
      var i, a, x, z;
      for (i = 0; i < 80; i++) { a = r() * 6.283; P.push([r() * 2 - 1, 0.08 * Math.sin(a), 0.08 * Math.cos(a)]); }
      for (i = 0; i < 80; i++) { z = r() * 1.9 - 0.95; x = -0.25 + r() * 0.35 + Math.abs(z) * 0.35; P.push([x, 0.01, z]); }
      for (i = 0; i < 20; i++) P.push([0.72 + r() * 0.22, r() * 0.38, 0]);
      for (i = 0; i < 20; i++) { z = r() * 0.6 - 0.3; P.push([0.78 + r() * 0.16 + Math.abs(z) * 0.2, 0.02, z]); }
    }
    function chair(r, P) {
      var i, c;
      for (i = 0; i < 70; i++) P.push([r() - 0.5, -0.05, r() - 0.5]);
      for (i = 0; i < 70; i++) P.push([r() - 0.5, -0.05 + r() * 0.85, -0.5]);
      for (i = 0; i < 60; i++) { c = i % 4; P.push([c & 1 ? 0.46 : -0.46, -0.05 - r() * 0.75, c & 2 ? 0.46 : -0.46]); }
    }
    // Entropies are illustrative; the routing decision is computed from them and the real keep ratio.
    var PRESETS = [
      { name: 'bg noise', shape: airplane, out: 28, jit: 0, hO: 0.78, hP: 0.24 },
      { name: 'bg noise', shape: chair, out: 22, jit: 0, hO: 0.70, hP: 0.28 },
      { name: 'jitter', shape: airplane, out: 0, jit: 0.07, hO: 0.42, hP: 0.40 }
    ];

    var S = {}, preset = 0, seed = 7;
    function build() {
      var pr = PRESETS[preset], r = rng(seed), P = [], i, j, k;
      pr.shape(r, P);
      if (pr.jit) P.forEach(function (p) { for (k = 0; k < 3; k++) p[k] += (r() + r() + r() - 1.5) * pr.jit * 1.4; });
      for (i = 0; i < pr.out;) {                       // outliers inside a ball, so they stay in frame
        var o = [r() * 2 - 1, r() * 2 - 1, r() * 2 - 1];
        if (o[0] * o[0] + o[1] * o[1] + o[2] * o[2] < 1) { o[1] *= 0.7; P.push(o); i++; }
      }
      function d2(a, b) { var x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2]; return x * x + y * y + z * z; }
      // farthest point sampling for token centres, kNN groups like Point-MAE patches
      var C = [0], best = P.map(function (p) { return d2(p, P[0]); });
      while (C.length < M) {
        var bi = 0;
        for (i = 1; i < P.length; i++) if (best[i] > best[bi]) bi = i;
        C.push(bi);
        for (i = 0; i < P.length; i++) best[i] = Math.min(best[i], d2(P[i], P[bi]));
      }
      // abnormality proxy: how spread out each token's kNN neighbourhood is
      var sc = C.map(function (c) {
        var ds = P.map(function (p) { return Math.sqrt(d2(p, P[c])); }).sort(function (a, b) { return a - b; });
        var s = 0;
        for (j = 1; j <= 12; j++) s += ds[j];
        return s / 12;
      });
      var own = P.map(function (p) {
        var bj = 0;
        for (j = 1; j < M; j++) if (d2(p, P[C[j]]) < d2(p, P[C[bj]])) bj = j;
        return bj;
      });
      var order = sc.map(function (_, i) { return i; }).sort(function (a, b) { return sc[a] - sc[b]; });
      var srt = order.map(function (i) { return sc[i]; }), lo = srt[0], hi = srt[M - 1];
      // Otsu on the sorted scores: split index that maximises between-class variance
      var kBest = 1, vBest = -1;
      for (k = 1; k < M; k++) {
        var m0 = 0, m1 = 0;
        for (j = 0; j < k; j++) m0 += srt[j];
        for (j = k; j < M; j++) m1 += srt[j];
        m0 /= k; m1 /= M - k;
        var v = k * (M - k) * (m0 - m1) * (m0 - m1);
        if (v > vBest) { vBest = v; kBest = k; }
      }
      var rank = [];
      order.forEach(function (ti, ri) { rank[ti] = ri; });
      var rho = kBest / M, hp = pr.hP / rho;
      S = { pr: pr, P: P, C: C, own: own, rank: rank, k: kBest, rho: rho, hp: hp, prune: hp < pr.hO,
        h: srt.map(function (s) { return 6 + 44 * (s - lo) / (hi - lo || 1); }) };

      svg.textContent = '';
      S.dots = P.map(function () { return el('circle', { r: 1.15 }); });
      S.toks = C.map(function () { return el('circle', { r: 5.5, 'stroke-width': 1, fill: 'none' }); });
      S.bars = S.h.map(function (_, i) { return el('rect', { x: BX + i * BW, width: BW - 1.5, y: BASE, height: 0 }); });
      S.base = el('line', { x1: BX - 2, x2: BX + M * BW, y1: BASE + 0.5, y2: BASE + 0.5, 'stroke-width': 1 });
      S.tau = el('line', { x1: 0, x2: 0, 'stroke-width': 1, 'stroke-dasharray': '2 2' });
      S.tauT = txt('τ*', 0, 11, 'middle');
      S.cor = txt(pr.name, 6, 12);
      S.lO = txt('orig  H', BX, 89);
      S.lP = txt('prune H/ρ', BX, 105);
      S.bO = el('rect', { x: 181, y: 84, height: 5, width: 0 });
      S.bP = el('rect', { x: 181, y: 100, height: 5, width: 0 });
      paint();
    }
    function txt(s, x, y, anchor) {
      var t = el('text', { x: x, y: y, 'font-size': 9, 'text-anchor': anchor || 'start' });
      t.style.fontFamily = 'var(--font-mono)';
      t.textContent = s;
      return t;
    }

    var col = {};
    function paint() {
      ['text', 'text-2', 'muted', 'line', 'red'].forEach(function (n) { col[n] = ctx.color(n); });
      [S.tauT, S.cor].forEach(function (t) { t.setAttribute('fill', col.muted); });
      S.base.setAttribute('stroke', col.line);
      S.tau.setAttribute('stroke', col.text);
    }
    ctx.onTheme(function () { paint(); draw(last); });

    var last = 0;
    function draw(ms) {
      last = ms;
      var t = ms % LOOP, ang = 0.7 + ms * 0.00035, ca = Math.cos(ang), sa = Math.sin(ang);
      var tilt = 0.6, ct = Math.cos(tilt), st = Math.sin(tilt);
      var out = clamp((t - 6400) / 500);                 // fade the analysis out before the loop restarts
      var split = t > 2900 && out < 0.5;
      function proj(p) {
        var x = p[0] * ca - p[2] * sa, z = p[0] * sa + p[2] * ca, y = p[1] * ct - z * st;
        z = p[1] * st + z * ct;
        var f = 3.2 / (3.2 + z);
        return [62 + x * 43 * f, 78 - y * 43 * f, z];
      }
      S.P.forEach(function (p, i) {
        var q = proj(p), red = split && S.rank[S.own[i]] >= S.k;
        S.dots[i].setAttribute('cx', q[0].toFixed(1));
        S.dots[i].setAttribute('cy', q[1].toFixed(1));
        S.dots[i].setAttribute('fill', red ? col.red : col['text-2']);
        S.dots[i].setAttribute('opacity', (0.75 - q[2] * 0.25).toFixed(2));
      });
      var tokA = ease((t - 200) / 500) * (1 - out);
      S.C.forEach(function (c, i) {
        var q = proj(S.P[c]), red = split && S.rank[i] >= S.k, e = S.toks[i];
        e.setAttribute('cx', q[0].toFixed(1));
        e.setAttribute('cy', q[1].toFixed(1));
        e.setAttribute('stroke', red ? col.red : col.muted);
        e.setAttribute('fill', red ? col.red : 'none');
        e.setAttribute('fill-opacity', 0.15);
        e.setAttribute('opacity', tokA.toFixed(2));
      });
      S.h.forEach(function (h, i) {
        var g = ease((t - 900 - i * 45) / 450) * (1 - out) * h;
        S.bars[i].setAttribute('y', (BASE - g).toFixed(1));
        S.bars[i].setAttribute('height', g.toFixed(1));
        S.bars[i].setAttribute('fill', split && i >= S.k ? col.red : col.muted);
      });
      S.base.setAttribute('opacity', 1 - out);
      var q = ease((t - 2500) / 400) * (1 - out), tx = BX + S.k * BW - 0.75;
      S.tau.setAttribute('x1', tx); S.tau.setAttribute('x2', tx);
      S.tau.setAttribute('y1', 14); S.tau.setAttribute('y2', (14 + q * 54).toFixed(1));
      S.tau.setAttribute('opacity', q.toFixed(2));
      S.tauT.setAttribute('x', tx);
      S.tauT.setAttribute('opacity', q.toFixed(2));
      var r = ease((t - 3500) / 600) * (1 - out), won = t > 4500 && out < 0.5;
      S.bO.setAttribute('width', (Math.min(S.pr.hO, 1) * 40 * r).toFixed(1));
      S.bP.setAttribute('width', (Math.min(S.hp, 1) * 40 * r).toFixed(1));
      [[S.lO, S.bO, !S.prune], [S.lP, S.bP, S.prune]].forEach(function (row) {
        var win = won && row[2];
        row[0].setAttribute('fill', win ? col.text : col.muted);
        row[0].setAttribute('font-weight', win ? 600 : 400);
        row[0].setAttribute('opacity', (r * (won && !row[2] ? 0.55 : 1)).toFixed(2));
        row[1].setAttribute('fill', win ? col.red : col['text-2']);
        row[1].setAttribute('opacity', won && !row[2] ? 0.35 : 0.8);
      });
    }

    var raf = 0, t0 = 0;
    function tick(now) { draw(now - t0); raf = requestAnimationFrame(tick); }
    host.addEventListener('click', function () {
      preset = (preset + 1) % PRESETS.length;
      seed += 13;
      build();
      t0 = performance.now();
      draw(ctx.reduced ? 5500 : 0);
    });
    build();
    draw(5500);                                          // a full still: split, threshold and routing all visible
    if (!ctx.reduced) last = 0;                          // the live loop begins from the bare point cloud
    return {
      start: function () {
        if (raf) return;
        t0 = performance.now() - (last % LOOP);
        draw(last);
        raf = requestAnimationFrame(tick);
      },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
