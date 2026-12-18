/* Research direction: agent AI test-time adaptation (concept figure).
   Left: the web page the agent acts on. Right: its plan, step by step toward a goal. Each step is a tool call
   (the cursor clicks) whose observation is the page changing. Mid-task the page changes (the button moves, is
   renamed, or a pop-up covers it) and the next action fails. The failed step feeds a TTA pulse that adapts the
   agent, the step is rewritten and the rest of the plan succeeds. Click picks the next change. */
(function () {
  'use strict';
  PubAnim.register('dir-agent', function (host, ctx) {
    var W = 230, H = 144, PERIOD = 8.6, RX = 206, RY = 30, LX = 114, ROWY = [54, 70, 86, 102];
    var OK = String.fromCharCode(0x2713), NO = String.fromCharCode(0x2717);
    var KINDS = ['button moved', 'renamed', 'pop-up'];
    var FIX = ['click Buy', 'click Order', 'close, Buy'];
    var BTN0 = [14, 92], BTN1 = [62, 70], BW = 34, BH = 13, START = [88, 60], SEARCH = [44, 40], XBTN = [93, 76];

    var cv = document.createElement('canvas'), g = cv.getContext('2d');
    var hint = document.createElement('span'); hint.className = 'pub-anim-hint';
    host.appendChild(cv); host.appendChild(hint);
    var col = {}, font = 'monospace';
    function theme() {
      ['text', 'text-2', 'muted', 'line', 'bg-2'].forEach(function (k) { col[k] = ctx.color(k) || '#888'; });
      col.acc = ctx.color('st-agent') || ctx.color('red') || '#e3173e';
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
    function center(b) { return [b[0] + BW - 6, b[1] + BH - 3]; }   // click point, right of the label

    function page(k, s, res, paid, popA, misA) {
      g.lineWidth = 1; g.strokeStyle = col.muted; g.strokeRect(8.5, 20.5, 96, 92);
      g.fillStyle = col.muted; g.globalAlpha = 0.35; g.fillRect(9, 21, 95, 8); g.globalAlpha = 1;
      [14, 19, 24].forEach(function (x) { g.fillStyle = col.muted; g.beginPath(); g.arc(x, 25, 1.3, 0, 6.283); g.fill(); });
      g.strokeStyle = col.muted; g.strokeRect(14.5, 34.5, 62, 9);                                     // search bar
      g.beginPath(); g.arc(70, 38.6, 2.3, 0, 6.283); g.moveTo(71.7, 40.3); g.lineTo(73.5, 42); g.stroke();
      if (res > 0) {                                                                                  // results
        g.globalAlpha = res * 0.6; g.fillStyle = col.muted;
        g.fillRect(14, 49, 13, 13); g.fillRect(31, 50, 42, 3); g.fillRect(31, 57, 28, 3); g.globalAlpha = 1;
      }
      var b = k === 0 ? mix(BTN0, BTN1, s) : BTN0, name = k === 1 && s > 0.5 ? 'Order' : 'Buy';
      g.globalAlpha = k === 1 ? Math.abs(s - 0.5) * 2 : 1;
      g.fillStyle = col['text-2']; g.fillRect(b[0], b[1], BW, BH);
      label(name, b[0] + BW / 2, b[1] + 9.5, col['bg-2'], 'center', '700');
      g.globalAlpha = 1;
      if (misA > 0) { g.globalAlpha = misA; g.strokeStyle = col.acc; g.lineWidth = 1.5; g.strokeRect(b[0] - 1.5, b[1] - 1.5, BW + 3, BH + 3); g.globalAlpha = 1; }
      if (popA > 0) {                                                                                 // pop-up over the button
        var y = 68 + (1 - popA) * 6;
        g.globalAlpha = popA; g.fillStyle = col['bg-2']; g.fillRect(12, y, 88, 40);
        g.strokeStyle = col['text-2']; g.lineWidth = 1; g.strokeRect(12.5, y + 0.5, 87, 39);
        g.fillStyle = col.muted; g.fillRect(18, y + 14, 50, 3); g.fillRect(18, y + 21, 36, 3); g.fillRect(18, y + 28, 44, 3);
        label('\u00d7', XBTN[0], y + 11, col.text, 'center', '700', 11); g.globalAlpha = 1;
      }
      if (paid > 0) { g.globalAlpha = paid; label(OK + ' paid', 99, 106, col.text, 'right', '700'); g.globalAlpha = 1; }
    }
    function cursor(p) {
      var x = p[0], y = p[1];
      g.fillStyle = col.text; g.strokeStyle = col['bg-2']; g.lineWidth = 1; g.lineJoin = 'round';
      g.beginPath(); g.moveTo(x, y); g.lineTo(x, y + 11); g.lineTo(x + 2.8, y + 8.4); g.lineTo(x + 5, y + 12.6);
      g.lineTo(x + 6.8, y + 11.8); g.lineTo(x + 4.6, y + 7.6); g.lineTo(x + 8, y + 7.6); g.closePath(); g.fill(); g.stroke();
    }
    function clickRing(p, t, at, c) {
      var u = (t - at) / 0.4; if (u < 0 || u > 1) return;
      g.globalAlpha = 1 - u; g.strokeStyle = c; g.lineWidth = 1.4;
      g.beginPath(); g.arc(p[0], p[1], 3 + u * 8, 0, 6.283); g.stroke(); g.globalAlpha = 1;
    }
    function ring(rot, on, pulse) {
      var R = 13, a1 = rot + 4.6;
      if (pulse > 0 && pulse < 1) {
        g.globalAlpha = 1 - pulse; g.strokeStyle = col.acc; g.lineWidth = 1;
        g.beginPath(); g.arc(RX, RY, R + pulse * 12, 0, 6.283); g.stroke();
      }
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
      var k = kind, s = ramp(t, 1.6, 2.2), hit = k === 0 ? center(BTN1) : k === 1 ? center(BTN0) : XBTN;
      var t2 = k === 2 ? 6.2 : 5.5, on = t > 3.5 && t < 4.8, rw = ramp(t, 4.0, 4.6);
      // Cursor: start -> search bar -> (failed) button -> adapted target (-> button behind the closed pop-up).
      var fail = center(BTN0);
      var c = t < 2.2 ? mix(START, SEARCH, ramp(t, 0.4, 1.0)) : t < 4.8 ? mix(SEARCH, fail, ramp(t, 2.2, 2.9)) : mix(fail, hit, ramp(t, 4.8, 5.4));
      if (k === 2 && t >= 5.6) c = mix(XBTN, center(BTN0), ramp(t, 5.6, 6.1));
      var popA = k === 2 ? s * (1 - ramp(t, 5.5, 5.8)) : 0, misA = k === 1 && t > 3 && t < 4.8 ? 1 : 0;
      page(k, s, ramp(t, 1.2, 1.5), ramp(t, t2 + 0.4, t2 + 0.7), popA, misA);
      clickRing(SEARCH, t, 1.05, col.text);
      clickRing(fail, t, 2.95, col.acc);
      clickRing(hit, t, 5.45, col.text);
      if (k === 2) clickRing(center(BTN0), t, 6.15, col.text);
      cursor(c);

      // Plan: pending steps muted, done steps with a check, the failed one crossed, then rewritten.
      label('plan', LX, 36, col.muted);
      var rows = [['1 search', t > 1.3 ? 1 : 0], ['2 click Buy', t > t2 ? 1 : t > 3 && rw < 1 ? -1 : 0],
                  ['3 pay', t > t2 + 0.6 ? 1 : 0], ['\u2192 goal', t > t2 + 1 ? 2 : 0]];
      var a0 = ramp(t, 0, 0.4);
      rows.forEach(function (r, i) {
        var y = ROWY[i], st = r[1], color = st === -1 ? col.acc : st > 0 ? col.text : col.muted;
        g.globalAlpha = a0;
        if (i === 1 && rw > 0) {   // rewrite the failed step
          g.globalAlpha = a0 * (1 - rw); label(r[0], LX, y, col.acc, 'left', '500', 10);
          g.globalAlpha = a0 * rw; label('2 ' + FIX[k], LX, y, st > 0 ? col.text : col.acc, 'left', '600', 10);
        } else label(r[0], LX, y, color, 'left', st === 2 ? '700' : '500', 10);
        g.globalAlpha = 1;
        if (st === -1) { g.globalAlpha = 1 - rw; g.fillStyle = col.acc; g.fillRect(LX + 12, y - 3.6, g.measureText(r[0]).width - 12, 1.1); g.globalAlpha = 1; }
        if (st !== 0) label(st === -1 ? NO : OK, 224, y + 1, st === 1 ? col.text : col.acc, 'right', '700', 12);
      });
      // The failed step (unlabeled feedback) flies up into the TTA arrow, which pulses while it adapts.
      var fly = ramp(t, 3.1, 3.6);
      if (fly > 0 && fly < 1) {
        g.fillStyle = col.acc; g.beginPath(); g.arc(210 + (RX - 6 - 210) * fly, ROWY[1] - 6 + (RY + 13 - ROWY[1] + 6) * fly, 2.2, 0, 6.283); g.fill();
      }
      ring(rot, on, on ? ((t - 3.5) / 0.65) % 1 : 0);
      var phase = t < 1.6 ? 'run' : t < 3.5 ? KINDS[k] : t < 4.8 ? 'TTA' : 'adapted';
      label(phase, 6, 12, phase === 'TTA' ? col.acc : col['text-2']);
    }
    function frame(now) {
      var dt = last ? Math.min(0.05, (now - last) / 1000) : 0; last = now;
      t += dt;
      if (t > 3.5 && t < 4.8) rot += dt * 4;
      if (t >= PERIOD) t = 0;
      draw();
      raf = requestAnimationFrame(frame);
    }
    hint.textContent = 'click: new change';
    host.style.cursor = 'pointer';
    host.addEventListener('click', function () { kind = (kind + 1) % 3; t = 0; draw(); });
    if (ctx.reduced) t = 7.6;
    draw();
    return {
      start: function () { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } },
      stop: function () { cancelAnimationFrame(raf); raf = 0; }
    };
  });
})();
