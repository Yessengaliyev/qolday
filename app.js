// Qolday — переводчик казахского жестового языка (PWA).
// Камера → MediaPipe Hand Landmarker (21 точка) → признаки → kNN по записанным образцам.
import { STRINGS, ALPHABET, PHRASES } from './i18n.js';
import * as Cloud from './cloud.js';

const MP_VER = '0.10.14';
const MP_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VER}`;
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

/* =========================================================
   Язык интерфейса
   ========================================================= */
// Интерфейс только на казахском
const lang = 'kk';
const t = (k) => STRINGS.kk[k] ?? k;

function applyLang() {
  document.documentElement.lang = lang;
  $$('[data-i18n]').forEach((el) => { el.innerHTML = t(el.dataset.i18n); });
  $$('[data-i18n-ph]').forEach((el) => { el.placeholder = t(el.dataset.i18nPh); });
  $$('[data-i18n-aria]').forEach((el) => { el.setAttribute('aria-label', t(el.dataset.i18nAria)); });
  $('#signText').dataset.empty = t('talk.empty');
  $('#heardText').dataset.empty = t('talk.heardEmpty');
  Phrases.render();
  Cam.refreshMsg();
  updateMicLabel();
  Acct.render(); // applyLang вызывается только после объявления Acct (старт в конце файла)
  Cloud.setLang(lang);
}

function toast(msg, ms = 2200) {
  const el = $('#toast');
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.hidden = true; }, ms);
}

/* =========================================================
   Голос
   ========================================================= */
function speak(text, langHint) {
  if (!('speechSynthesis' in window) || !text.trim()) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  const isKk = langHint ? langHint === 'kk' : /[әғқңөұүһі]/i.test(text) || lang === 'kk';
  const voices = speechSynthesis.getVoices();
  const v = (isKk && voices.find((x) => x.lang.toLowerCase().startsWith('kk'))) ||
    voices.find((x) => x.lang.toLowerCase().startsWith('ru')); // казахского голоса в системе часто нет — тогда читает русский голос
  if (v) { u.voice = v; u.lang = v.lang; } else { u.lang = isKk ? 'kk-KZ' : 'ru-RU'; }
  u.rate = 0.95;
  speechSynthesis.speak(u);
}
if ('speechSynthesis' in window) speechSynthesis.getVoices();

/* =========================================================
   Модель: образцы жестов + kNN
   ========================================================= */
// Источники образцов:
//  local  — гость: записи хранятся в этом браузере (localStorage)
//  mine   — вошедший пользователь: его записи в облаке
//  shared — общая база: записи всех пользователей из облака
const Model = {
  KEY: 'qolday_dataset_v1',
  PER_LABEL: 240,    // не больше образцов на жест (скорость распознавания)
  local: {},         // label -> [[63 числа], ...]
  mine: new Map(),   // docId -> {label, feats}
  shared: new Map(), // docId -> {uid, label, feats}
  user: null,
  useShared: localStorage.getItem('qolday_use_shared') !== '0',
  data: {},          // итоговая база для распознавания
  thr: 0.9,          // максимальное расстояние до ближайшего образца
  load() {
    try { this.local = JSON.parse(localStorage.getItem(this.KEY)) || {}; } catch { this.local = {}; }
    this.rebuild();
  },
  saveLocal() { localStorage.setItem(this.KEY, JSON.stringify(this.local)); },
  rebuild() {
    const out = {};
    const push = (l, f) => { (out[l] ||= []).push(...f); };
    if (this.user) for (const d of this.mine.values()) push(d.label, d.feats);
    else for (const [l, f] of Object.entries(this.local)) push(l, f);
    if (this.useShared) {
      for (const [id, d] of this.shared) {
        if (this.mine.has(id) || (this.user && d.uid === this.user.uid)) continue;
        push(d.label, d.feats);
      }
    }
    for (const l in out) if (out[l].length > this.PER_LABEL) out[l] = out[l].slice(0, this.PER_LABEL);
    this.data = out;
    // признаки «в координатах ладони» считаем один раз для всех образцов
    this.index = [];
    for (const [l, arr] of Object.entries(out)) for (const f of arr) this.index.push({ l, c: canon(f) });
    // для одной руки — плоский массив чисел: так поиск в разы быстрее (важно для телефона)
    const one = this.index.filter((s) => s.c.n === 1);
    this.flat = new Float32Array(one.length * HAND_D);
    this.flatL = one.map((s) => s.l);
    one.forEach((s, i) => this.flat.set(s.c.h[0], i * HAND_D));
    this.has2 = this.index.some((s) => s.c.n === 2);
    this.calibrate();
  },
  index: [],         // [{l: метка, c: признаки ладони}]
  flat: new Float32Array(0), flatL: [], has2: false,
  labels() { return Object.keys(this.data).filter((k) => this.data[k].length); },
  count(l) { return (this.data[l] || []).length; },
  // сколько образцов записал сам пользователь
  myCount(l) {
    if (!this.user) return (this.local[l] || []).length;
    let n = 0;
    for (const d of this.mine.values()) if (d.label === l) n += d.feats.length;
    return n;
  },
  myTotal() {
    if (!this.user) return Object.values(this.local).reduce((s, a) => s + a.length, 0);
    let n = 0;
    for (const d of this.mine.values()) n += d.feats.length;
    return n;
  },
  // сколько образцов жеста от других людей
  communityCount(l) {
    let n = 0;
    for (const [id, d] of this.shared) if (d.label === l && !this.mine.has(id) && d.uid !== this.user?.uid) n += d.feats.length;
    return n;
  },
  myLabels() {
    if (!this.user) return Object.keys(this.local).filter((l) => this.local[l].length);
    return [...new Set([...this.mine.values()].map((d) => d.label))];
  },
  add(label, feats) {
    if (this.user && Cloud.ready()) {
      const id = Cloud.addSample(this.user.uid, label, feats);
      this.mine.set(id, { label, feats });
      this.shared.set(id, { uid: this.user.uid, label, feats });
    } else {
      (this.local[label] ||= []).push(...feats);
      this.saveLocal();
    }
    this.rebuild();
  },
  async remove(label) {
    if (this.user && Cloud.ready()) {
      const ids = [...this.mine].filter(([, d]) => d.label === label).map(([id]) => id);
      ids.forEach((id) => { this.mine.delete(id); this.shared.delete(id); });
      this.rebuild();
      await Cloud.deleteSamples(ids);
    } else {
      delete this.local[label];
      this.saveLocal();
      this.rebuild();
    }
  },
  setShared(on) {
    this.useShared = on;
    localStorage.setItem('qolday_use_shared', on ? '1' : '0');
    this.rebuild();
  },
  ready() { return this.labels().length >= 1; },
  // порог по разбросу внутри классов: медиана расстояния до ближайшего соседа своего класса × 4
  calibrate() {
    const d = [];
    const byLabel = {};
    for (const s of this.index) (byLabel[s.l + '|' + s.c.n] ||= []).push(s.c);
    for (const s of Object.values(byLabel)) {
      for (let i = 0; i < s.length; i += 3) {
        let best = Infinity;
        for (let j = 0; j < s.length; j++) if (j !== i) best = Math.min(best, cdist(s[i], s[j]));
        if (best < Infinity) d.push(best);
      }
    }
    if (d.length < 5) { this.thr = 0.7; return; }
    d.sort((a, b) => a - b);
    this.thr = Math.min(1.2, Math.max(0.35, d[Math.floor(d.length / 2)] * 4));
  },
  // Ищет, к какому жесту ближе всего. Сравнивает только с образцами с тем же числом рук.
  // Строгая зона (до thr) — принимаем сразу. Мягкая зона (до thr × 1.7) — принимаем, если этот жест
  // заметно ближе любого другого: так жест узнаётся, даже если сделан примерно.
  predict(f) {
    const c = canon(f);
    const all = c.n === 1 ? this.nearest1(c) : [];
    if (c.n === 2) for (const s of this.index) if (s.c.n === 2) all.push([cdist(c, s.c), s.l]);
    if (!all.length) return null;
    all.sort((a, b) => a[0] - b[0]);
    const d1 = all[0][0];
    const other = all.find((x) => x[1] !== all[0][1]);
    const d2 = other ? other[0] : Infinity;
    const loose = this.thr * 1.7;
    const no = { label: null, conf: 0, d: d1 / this.thr };
    if (d1 > loose) return no;
    if (d1 > this.thr && d1 > d2 * 0.75) return no;
    const k = Math.min(7, all.length);
    const votes = {};
    for (let i = 0; i < k; i++) {
      if (all[i][0] > Math.max(loose, d1 * 1.3)) break;
      votes[all[i][1]] = (votes[all[i][1]] || 0) + 1 / (1 + all[i][0] * 4);
    }
    const ranked = Object.entries(votes).sort((a, b) => b[1] - a[1]);
    const sum = ranked.reduce((s, x) => s + x[1], 0);
    const conf = ranked[0][1] / sum;
    return conf >= 0.5 ? { label: ranked[0][0], conf, d: d1 / this.thr } : { ...no, conf };
  },
  // одна рука: 8 ближайших образцов + ближайший образец каждого другого жеста, без лишних массивов
  nearest1(c) {
    const q = c.h[0], qm = c.m[0], M = this.flat, L = this.flatL, D = HAND_D;
    const K = 8, top = [];
    const bestBy = new Map();
    for (let i = 0, o = 0; i < L.length; i++, o += D) {
      let a = 0, b = 0;
      for (let j = 0; j < D; j++) {
        const v = M[o + j];
        const x = q[j] - v, y = qm[j] - v;
        a += x * x; b += y * y;
      }
      const d = Math.sqrt(a < b ? a : b), l = L[i];
      const pb = bestBy.get(l);
      if (pb === undefined || d < pb) bestBy.set(l, d);
      if (top.length < K || d < top[top.length - 1][0]) {
        let k = top.length < K ? top.length : K - 1;
        while (k > 0 && top[k - 1][0] > d) { top[k] = top[k - 1]; k--; }
        top[k] = [d, l];
      }
    }
    // добавляем лучших представителей остальных жестов — нужно для сравнения «насколько ближе других»
    const inTop = new Set(top.map((x) => x[1]));
    for (const [l, d] of bestBy) if (!inTop.has(l)) top.push([d, l]);
    return top;
  },
  // несколько вариантов кадра: первый — обе руки вместе, дальше — каждая рука отдельно.
  // Если жест из двух рук узнан уверенно — он главнее (руки двуручного жеста сами по себе часто похожи на буквы).
  // Иначе берём самую близкую букву из отдельных рук (вторая рука может быть просто в кадре).
  predictAny(list) {
    let best = null;
    for (const [i, f] of list.entries()) {
      const p = this.predict(f);
      if (!p?.label) continue;
      if (i === 0 && handsOf(f) === 2 && p.d <= 1) return p;
      if (!best || p.d < best.d) best = p;
    }
    return best || { label: null, conf: 0 };
  },
  // образец «посередине» класса — рисуем как подсказку (берём самый частый вариант: 1 или 2 руки)
  medoid(label) {
    let s = this.data[label];
    if (!s?.length) return null;
    const two = s.filter((f) => handsOf(f) === 2);
    s = two.length * 2 > s.length ? two : s.filter((f) => handsOf(f) === 1);
    let best = s[0], bestD = Infinity;
    const step = Math.max(1, Math.floor(s.length / 30));
    const cs = s.map(canon);
    for (let i = 0; i < s.length; i += step) {
      let sum = 0;
      for (let j = 0; j < s.length; j += step) sum += cdist(cs[i], cs[j]);
      if (sum < bestD) { bestD = sum; best = s[i]; }
    }
    return best;
  },
};

/* Признаки жеста.
   Образец (то, что хранится): 1 рука — 63 числа, 2 руки — 129 чисел (рука слева на кадре, рука справа,
   и где вторая рука относительно первой).
   Для сравнения каждая рука переводится в «координаты ладони»: оси строятся по самой руке
   (Y — от запястья к среднему пальцу, X — от указательного к мизинцу, Z — перпендикуляр к ладони),
   поэтому место в кадре, наклон, поворот и расстояние почти не влияют.
   К координатам точек добавляется «форма всей кисти»: насколько согнут каждый сустав и куда смотрит
   каждый палец. Эти признаки грубее координат, поэтому жест узнаётся и когда сделан не идеально точно. */
const ZW = 0.5;  // глубина у MediaPipe шумная — вес меньше
const OW = 0.35; // вес направления пальцев на экране
const CW = 0.55; // вес точных координат точек
const AW = 0.9;  // вес сгибов суставов
const DW = 0.6;  // вес направлений пальцев
const RW = 0.35; // вес взаимного положения двух рук
const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];
const HAND_D = 95; // длина описания одной руки: 65 координат + 15 сгибов + 15 направлений

const dot3 = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
const sub3 = (u, v) => [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
const norm3 = (u) => { const l = Math.hypot(u[0], u[1], u[2]) || 1; return [u[0] / l, u[1] / l, u[2] / l]; };

// одна рука (63 числа) → описание длиной HAND_D
function handDesc(f) {
  const o = [f[0], f[1], f[2]];
  const pt = (i) => [f[i * 3] - o[0], f[i * 3 + 1] - o[1], f[i * 3 + 2] - o[2]];
  const yv = pt(9);
  const s = Math.hypot(yv[0], yv[1], yv[2]) || 1;
  const y = [yv[0] / s, yv[1] / s, yv[2] / s];
  let x = sub3(pt(17), pt(5));
  const k = dot3(x, y);
  x = norm3([x[0] - k * y[0], x[1] - k * y[1], x[2] - k * y[2]]);
  const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  const P = [];
  for (let i = 0; i < 21; i++) { const v = pt(i); P.push([dot3(v, x) / s, dot3(v, y) / s, dot3(v, z) / s]); }
  const out = new Float32Array(HAND_D);
  for (let i = 0; i < 21; i++) {
    out[i * 3] = P[i][0] * CW;
    out[i * 3 + 1] = P[i][1] * CW;
    out[i * 3 + 2] = P[i][2] * ZW * CW;
  }
  const l2 = Math.hypot(yv[0], yv[1]) || 1;
  out[63] = (yv[0] / l2) * OW;
  out[64] = (yv[1] / l2) * OW;
  let a = 65, d = 80;
  for (const ch of FINGERS) {
    const pts = [P[0], ...ch.map((i) => P[i])];
    for (let j = 1; j <= 3; j++) {
      const u = norm3(sub3(pts[j], pts[j - 1])), w = norm3(sub3(pts[j + 1], pts[j]));
      out[a++] = (Math.acos(Math.max(-1, Math.min(1, dot3(u, w)))) / Math.PI) * AW; // 0 — прямой, 1 — согнут назад
    }
    const dir = norm3(sub3(pts[4], pts[1]));
    out[d++] = dir[0] * DW; out[d++] = dir[1] * DW; out[d++] = dir[2] * ZW * DW;
  }
  return out;
}
// та же рука в зеркале (левая ↔ правая): меняют знак глубина относительно ладони и направление по X на экране
function mirrorHand(c) {
  const m = Float32Array.from(c);
  for (let i = 2; i < 63; i += 3) m[i] = -m[i];
  m[63] = -m[63];
  for (let i = 82; i < HAND_D; i += 3) m[i] = -m[i];
  return m;
}
function sq(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
  return s;
}
// образец → то, что сравниваем: { n: число рук, h: [описания рук], r: взаимное положение }
function canon(f) {
  if (f.length >= 129) {
    const a = handDesc(f.slice(0, 63)), b = handDesc(f.slice(63, 126));
    const r = [f[126] * RW, f[127] * RW, f[128] * RW * ZW];
    return { n: 2, h: [a, b], m: [mirrorHand(a), mirrorHand(b)], r };
  }
  const a = handDesc(f);
  return { n: 1, h: [a], m: [mirrorHand(a)] };
}
// расстояние между двумя «канонами» с одинаковым числом рук.
// Каждая рука может оказаться зеркальной (MediaPipe путает левую/правую, человек — левша).
function cdist(q, s) {
  const hd = (i, j) => Math.min(sq(q.h[i], s.h[j]), sq(q.m[i], s.h[j]));
  if (q.n === 1) return Math.sqrt(hd(0, 0));
  const r = q.r, t = s.r;
  // как есть / две руки поменялись местами (зеркальный показ)
  const same = (hd(0, 0) + hd(1, 1)) / 2 + sq(r, t);
  const swap = (hd(0, 1) + hd(1, 0)) / 2 + sq([r[0], -r[1], -r[2]], t);
  return Math.sqrt(Math.min(same, swap));
}

// Признаки одной руки: точки относительно запястья, нормированы на размер ладони, левая рука зеркалится в правую
function features(lm, handedness, aspect) {
  const w = lm[0];
  let pts = lm.map((p) => [(p.x - w.x) * aspect, p.y - w.y, p.z - w.z]);
  if (handedness === 'Left') pts = pts.map((p) => [-p[0], p[1], p[2]]);
  const s = Math.hypot(pts[9][0], pts[9][1], pts[9][2]) || 1;
  return pts.flatMap((p) => p.map((v) => Math.round((v / s) * 1000) / 1000));
}
// Признаки двух рук: рука слева на кадре, рука справа (без зеркалирования — так их можно нарисовать),
// и вектор от первого запястья ко второму в размерах ладони
function features2(lmA, lmB, aspect) {
  const one = (lm) => {
    const w = lm[0];
    const pts = lm.map((p) => [(p.x - w.x) * aspect, p.y - w.y, p.z - w.z]);
    return { pts, s: Math.hypot(pts[9][0], pts[9][1], pts[9][2]) || 1 };
  };
  const A = one(lmA), B = one(lmB);
  const s = (A.s + B.s) / 2;
  const r3 = (v) => Math.round(v * 1000) / 1000;
  const rel = [(lmB[0].x - lmA[0].x) * aspect / s, (lmB[0].y - lmA[0].y) / s, (lmB[0].z - lmA[0].z) / s];
  return [
    ...A.pts.flatMap((p) => p.map((v) => r3(v / A.s))),
    ...B.pts.flatMap((p) => p.map((v) => r3(v / B.s))),
    ...rel.map(r3),
  ];
}
const handsOf = (f) => (f.length >= 129 ? 2 : 1);

const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

/* =========================================================
   Камера (одна на всё приложение, переносится между разделами)
   ========================================================= */
const Cam = {
  stage: null, video: null, canvas: null, ctx: null, stream: null,
  landmarker: null, loading: null, running: false, facing: 'user',
  onFrame: null, lastT: -1, msgKey: 'cam.start', buf: [], where: '', nHands: 2, switching: false,

  init() {
    const node = $('#camTpl').content.firstElementChild.cloneNode(true);
    this.stage = node;
    this.video = $('video', node);
    this.canvas = $('canvas', node);
    this.ctx = this.canvas.getContext('2d');
    $('[data-cam-start]', node).addEventListener('click', () => this.start());
    $('[data-cam-switch]', node).addEventListener('click', () => {
      this.facing = this.facing === 'user' ? 'environment' : 'user';
      this.stop(); this.start();
    });
  },
  attach(slot, onFrame) {
    this.where = slot.dataset.slot;
    slot.appendChild(this.stage);
    this.onFrame = onFrame;
    this.buf = [];
    applyLangTo(this.stage);
  },
  refreshMsg() {
    if (!this.stage) return;
    applyLangTo(this.stage);
    $('.stage-msg', this.stage).textContent = this.msgKey === 'cam.start' ? '' : t(this.msgKey);
  },
  setMsg(k, showBtn) {
    this.msgKey = k;
    $('[data-cam-start]', this.stage).hidden = !showBtn;
    this.refreshMsg();
  },
  async loadModel() {
    if (this.landmarker) return this.landmarker;
    if (!this.loading) {
      this.loading = (async () => {
        const { FilesetResolver, HandLandmarker } = await import(`${MP_URL}/vision_bundle.mjs`);
        const fs = await FilesetResolver.forVisionTasks(`${MP_URL}/wasm`);
        const opts = (delegate) => ({
          baseOptions: { modelAssetPath: MODEL_URL, delegate },
          runningMode: 'VIDEO', numHands: 2, // потом меняется в loop()
          minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
        });
        try { this.landmarker = await HandLandmarker.createFromOptions(fs, opts('GPU')); }
        catch { this.landmarker = await HandLandmarker.createFromOptions(fs, opts('CPU')); }
        return this.landmarker;
      })();
    }
    return this.loading;
  },
  async start() {
    if (this.running) return;
    this.setMsg('cam.loading', false);
    try {
      const [stream] = await Promise.all([
        navigator.mediaDevices.getUserMedia({ video: { facingMode: this.facing, width: { ideal: 960 }, height: { ideal: 720 } }, audio: false }),
        this.loadModel(),
      ]);
      this.stream = stream;
      this.video.srcObject = stream;
      await this.video.play();
      this.stage.classList.toggle('mirror', this.facing === 'user');
      this.stage.classList.add('live');
      this.running = true;
      this.loop();
    } catch (e) {
      console.error(e);
      const denied = e && (e.name === 'NotAllowedError' || e.name === 'SecurityError');
      this.setMsg(denied ? 'cam.denied' : 'cam.loading', true);
      if (!denied) $('.stage-msg', this.stage).textContent = String(e.message || e);
    }
  },
  stop() {
    this.running = false;
    this.stream?.getTracks().forEach((tr) => tr.stop());
    this.stream = null;
    this.stage?.classList.remove('live');
    this.setMsg('cam.start', true);
    $('.pred', this.stage).hidden = true;
  },
  loop() {
    if (!this.running) return;
    requestAnimationFrame(() => this.loop());
    const v = this.video;
    if (v.readyState < 2 || v.currentTime === this.lastT) return;
    this.lastT = v.currentTime;
    if (this.canvas.width !== v.videoWidth) { this.canvas.width = v.videoWidth; this.canvas.height = v.videoHeight; }
    // Поиск второй руки замедляет камеру (MediaPipe ищет её в каждом кадре).
    // Поэтому 2 руки ищем в «Жест базасы» и там, где в базе есть жесты двумя руками.
    const want = this.where === 'train' || Model.has2 ? 2 : 1;
    if (want !== this.nHands && !this.switching) {
      this.switching = true;
      this.landmarker.setOptions({ numHands: want }).then(() => { this.nHands = want; }).catch(() => {}).finally(() => { this.switching = false; });
    }
    if (this.switching) return;
    const res = this.landmarker.detectForVideo(v, performance.now());
    const hands = (res.landmarks || []).map((lm, i) => ({ lm, hd: res.handedness?.[i]?.[0]?.categoryName }));
    hands.sort((a, b) => a.lm[0].x - b.lm[0].x); // слева направо по кадру
    this.draw(hands.map((h) => h.lm));
    let frame = { hand: false, hands: 0, label: null, conf: 0, feat: null };
    if (hands.length) {
      const aspect = v.videoWidth / v.videoHeight;
      const ones = hands.map((h) => features(h.lm, h.hd, aspect));
      const feat = hands.length >= 2 ? features2(hands[0].lm, hands[1].lm, aspect) : ones[0];
      // две руки: жест из двух рук, но если такого нет — может, одна рука показывает жест, а вторая просто в кадре
      const p = Model.predictAny(hands.length >= 2 ? [feat, ...ones] : ones);
      frame = { hand: true, hands: hands.length, feat, raw: p.label, conf: p.conf };
    }
    // сглаживание: метка засчитывается, если держится в 3 из 5 последних кадров (быстрый отклик)
    this.buf.push(frame.hand ? frame.raw : undefined);
    if (this.buf.length > 5) this.buf.shift();
    const cnt = {};
    this.buf.forEach((x) => { if (x) cnt[x] = (cnt[x] || 0) + 1; });
    const top = Object.entries(cnt).sort((a, b) => b[1] - a[1])[0];
    frame.label = top && top[1] >= 3 ? top[0] : null;
    this.onFrame?.(frame);
  },
  draw(list) {
    const { ctx, canvas } = this;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const lm of list) this.drawHand(lm);
  },
  drawHand(lm) {
    const { ctx, canvas } = this;
    const W = canvas.width, H = canvas.height;
    ctx.lineWidth = Math.max(3, W / 220);
    ctx.strokeStyle = 'rgba(46,196,220,.9)';
    ctx.lineCap = 'round';
    for (const [a, b] of BONES) {
      ctx.beginPath();
      ctx.moveTo(lm[a].x * W, lm[a].y * H);
      ctx.lineTo(lm[b].x * W, lm[b].y * H);
      ctx.stroke();
    }
    for (const [i, p] of lm.entries()) {
      ctx.beginPath();
      ctx.arc(p.x * W, p.y * H, i % 4 === 0 ? W / 110 : W / 150, 0, Math.PI * 2);
      ctx.fillStyle = i % 4 === 0 && i ? '#FFC93C' : '#F4F7F8';
      ctx.fill();
    }
  },
  // кружок с текущей меткой и прогрессом удержания
  showPred(label, progress, noHand) {
    const el = $('.pred', this.stage);
    el.hidden = false;
    el.classList.toggle('none', !label);
    $('.pred-label', el).textContent = label || t(noHand ? 'cam.noHand' : 'cam.unknown');
    $('.ring', el).style.strokeDashoffset = String(119.4 * (1 - Math.min(1, progress || 0)));
  },
};

function applyLangTo(root) {
  $$('[data-i18n]', root).forEach((el) => { el.innerHTML = t(el.dataset.i18n); });
  $$('[data-i18n-aria]', root).forEach((el) => { el.setAttribute('aria-label', t(el.dataset.i18nAria)); });
}

/* =========================================================
   Разговор
   ========================================================= */
const Talk = {
  text: '', HOLD: 350, stable: null, since: 0, committed: null, lastHand: 0, lastSeen: 0, spaced: true,
  GAP: 300, // столько мс жест должен пропасть, чтобы ту же букву можно было написать ещё раз
  enter() {
    Cam.attach($('[data-slot="talk"]'), (f) => this.frame(f));
    $('.panel-signer .model-warn').hidden = Model.ready();
    this.render();
  },
  frame(f) {
    const now = performance.now();
    if (!f.hand) {
      if (!this.spaced && this.text && now - this.lastHand > 1000) {
        if (!this.text.endsWith(' ')) this.text += ' ';
        this.spaced = true;
        this.render();
      }
      // камера на миг потеряла руку — это не повод писать ту же букву ещё раз
      this.stable = null;
      if (now - this.lastSeen > this.GAP) this.committed = null;
      Cam.showPred(null, 0, true);
      return;
    }
    this.lastHand = now;
    if (f.label !== this.stable) { this.stable = f.label; this.since = now; }
    if (!f.label) {
      if (now - this.lastSeen > this.GAP) this.committed = null;
      Cam.showPred(null, 0, false);
      return;
    }
    if (f.label === this.committed) this.lastSeen = now;
    const prog = f.label === this.committed ? 1 : (now - this.since) / this.HOLD;
    Cam.showPred(f.label, prog);
    if (f.label !== this.committed && prog >= 1) {
      this.commit(f.label);
      this.committed = f.label;
      this.lastSeen = now;
    }
  },
  commit(label) {
    if (label.length > 1) { // целое слово
      if (this.text && !this.text.endsWith(' ')) this.text += ' ';
      this.text += label + ' ';
    } else {
      this.text += label.toLowerCase();
    }
    this.spaced = false;
    navigator.vibrate?.(25);
    this.render();
  },
  render() {
    const el = $('#signText');
    el.textContent = '';
    if (!this.text) return;
    const s = this.text;
    el.append(document.createTextNode(s.charAt(0).toUpperCase() + s.slice(1)));
    const c = document.createElement('span'); c.className = 'caret'; el.append(c);
  },
};
$('#speakBtn').addEventListener('click', () => speak(Talk.text));
$('#spaceBtn').addEventListener('click', () => { Talk.text += ' '; Talk.spaced = true; Talk.render(); });
$('#backBtn').addEventListener('click', () => { Talk.text = Talk.text.slice(0, -1); Talk.render(); });
const clearSign = () => { Talk.text = ''; Talk.spaced = true; Talk.committed = null; Talk.render(); };
$('#clearBtn').addEventListener('click', clearSign);
$('#clearSignX').addEventListener('click', clearSign);
const clearHeard = () => { finalText = ''; renderHeard(); };
$('#clearHeardBtn').addEventListener('click', clearHeard);
$('#clearHeardX').addEventListener('click', clearHeard);
$('#flipChk').addEventListener('change', (e) => $('#hearingPanel').classList.toggle('flip', e.target.checked));

// распознавание речи слышащего
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let rec = null, listening = false, finalText = '';
function updateMicLabel() {
  const b = $('#micBtn');
  b.classList.toggle('on', listening);
  $('span', b).textContent = t(listening ? 'talk.micStop' : 'talk.mic');
}
function renderHeard(interim = '') {
  const el = $('#heardText');
  el.textContent = finalText;
  if (interim) { const s = document.createElement('span'); s.className = 'interim'; s.textContent = interim; el.append(s); }
  el.scrollTop = el.scrollHeight;
}
$('#micBtn').addEventListener('click', () => {
  if (!SR) { toast(t('talk.noSR'), 4000); return; }
  if (listening) { listening = false; rec?.stop(); updateMicLabel(); return; }
  rec = new SR();
  rec.lang = 'kk-KZ';
  rec.continuous = true;
  rec.interimResults = true;
  finalText = '';
  rec.onresult = (e) => {
    let interim = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      if (r.isFinal) finalText += r[0].transcript.trim() + '. ';
      else interim += r[0].transcript;
    }
    renderHeard(interim);
  };
  rec.onerror = (e) => { if (e.error === 'not-allowed') { listening = false; updateMicLabel(); toast(t('cam.denied')); } };
  rec.onend = () => { if (listening) { try { rec.start(); } catch { /* уже запущено */ } } };
  listening = true;
  updateMicLabel();
  rec.start();
});
$('#typeForm').addEventListener('submit', (e) => {
  e.preventDefault();
  const v = $('#typeInput').value.trim();
  if (!v) return;
  finalText = v;
  renderHeard();
  $('#typeInput').value = '';
});

/* =========================================================
   Учить (игра)
   ========================================================= */
const Learn = {
  target: null, score: 0, streak: 0, since: 0, done: false,
  pool() { return Model.labels().filter((l) => Model.count(l) >= 5); },
  enter() {
    const pool = this.pool();
    $('#learnWarn').hidden = pool.length >= 2;
    Cam.attach($('[data-slot="learn"]'), (f) => this.frame(f));
    if (!this.target || !pool.includes(this.target)) this.next();
  },
  next() {
    const pool = this.pool();
    this.done = false;
    const el = $('#target');
    el.classList.remove('ok');
    if (pool.length < 1) { this.target = null; el.textContent = '—'; drawRef(null); return; }
    let n;
    do { n = pool[Math.floor(Math.random() * pool.length)]; } while (pool.length > 1 && n === this.target);
    this.target = n;
    el.textContent = n;
    el.classList.toggle('small-word', n.length > 2);
    drawRef(Model.medoid(n));
    $('#holdBar').style.width = '0';
  },
  frame(f) {
    if (!this.target || this.done) { Cam.showPred(f.label, 0, !f.hand); return; }
    const now = performance.now();
    const hit = f.label === this.target;
    if (!hit) this.since = now;
    const prog = hit ? (now - this.since) / 300 : 0;
    $('#holdBar').style.width = `${Math.min(100, prog * 100)}%`;
    Cam.showPred(f.label, prog, !f.hand);
    if (prog >= 1) {
      this.done = true;
      this.score += 10 + this.streak * 2;
      this.streak += 1;
      $('#score').textContent = this.score;
      $('#streak').textContent = this.streak;
      $('#target').classList.add('ok');
      navigator.vibrate?.([30, 40, 30]);
      setTimeout(() => this.next(), 600);
    }
  },
};
$('#skipBtn').addEventListener('click', () => { Learn.streak = 0; $('#streak').textContent = '0'; Learn.next(); });

function drawRef(feat) {
  const c = $('#refCanvas'), ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  if (!feat) return;
  // одна или две руки (у второй руки точки сдвинуты на вектор между запястьями)
  const hands = [[]];
  for (let i = 0; i < 21; i++) hands[0].push([feat[i * 3], feat[i * 3 + 1]]);
  if (handsOf(feat) === 2) {
    const rx = feat[126], ry = feat[127];
    hands.push([]);
    for (let i = 21; i < 42; i++) hands[1].push([feat[i * 3] + rx, feat[i * 3 + 1] + ry]);
  }
  const all = hands.flat();
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const sc = (c.width - 40) / Math.max(maxX - minX, maxY - minY);
  const ox = (c.width - (maxX - minX) * sc) / 2, oy = (c.height - (maxY - minY) * sc) / 2;
  // образец показываем как в зеркале (так человек видит свою руку на экране)
  const P = (p) => [c.width - (ox + (p[0] - minX) * sc), oy + (p[1] - minY) * sc];
  const r = hands.length === 2 ? 0.6 : 1;
  ctx.lineWidth = 5 * r; ctx.lineCap = 'round'; ctx.strokeStyle = '#2EC4DC';
  for (const pts of hands) {
    for (const [a, b] of BONES) {
      const A = P(pts[a]), B = P(pts[b]);
      ctx.beginPath(); ctx.moveTo(...A); ctx.lineTo(...B); ctx.stroke();
    }
    pts.forEach((p, i) => {
      const [x, y] = P(p);
      ctx.beginPath(); ctx.arc(x, y, (i % 4 === 0 ? 6 : 4.5) * r, 0, Math.PI * 2);
      ctx.fillStyle = i % 4 === 0 && i ? '#FFC93C' : '#F4F7F8'; ctx.fill();
    });
  }
}

/* =========================================================
   Фразы
   ========================================================= */
const Phrases = {
  cat: 'sos',
  mine() { try { return JSON.parse(localStorage.getItem('qolday_phrases')) || []; } catch { return []; } },
  saveMine(a) { localStorage.setItem('qolday_phrases', JSON.stringify(a)); },
  render() {
    const cats = [...PHRASES, { id: 'mine', icon: '⭐', kk: t('ph.mine'), ru: t('ph.mine') }];
    $('#phCats').innerHTML = '';
    for (const c of cats) {
      const b = document.createElement('button');
      b.className = 'chip' + (c.id === this.cat ? ' on' : '');
      b.setAttribute('role', 'tab');
      b.textContent = `${c.icon} ${c[lang]}`;
      b.onclick = () => { this.cat = c.id; this.render(); };
      $('#phCats').append(b);
    }
    const grid = $('#phGrid');
    grid.innerHTML = '';
    $('#mineForm').hidden = this.cat !== 'mine';
    const items = this.cat === 'mine'
      ? this.mine().map((s) => [s, ''])
      : PHRASES.find((c) => c.id === this.cat).items;
    items.forEach(([kk, ru], idx) => {
      const main = kk; // только казахский текст
      const alt = '';
      const b = document.createElement('button');
      b.className = 'ph';
      b.innerHTML = `<span></span><small></small>`;
      b.firstChild.textContent = main;
      b.lastChild.textContent = alt;
      b.onclick = () => openSheet(main, alt);
      if (this.cat === 'mine') {
        const d = document.createElement('span');
        d.className = 'del'; d.textContent = '✕'; d.setAttribute('role', 'button'); d.setAttribute('aria-label', t('tr.delete'));
        d.onclick = (e) => { e.stopPropagation(); const m = this.mine(); m.splice(idx, 1); this.saveMine(m); this.render(); };
        b.append(d);
      }
      grid.append(b);
    });
  },
};
$('#mineForm').addEventListener('submit', (e) => {
  e.preventDefault();
  const v = $('#mineInput').value.trim();
  if (!v) return;
  const m = Phrases.mine(); m.push(v); Phrases.saveMine(m);
  $('#mineInput').value = '';
  Phrases.render();
});
let sheetText = '';
function openSheet(main, alt) {
  sheetText = main;
  $('#sheetMain').textContent = main;
  $('#sheetAlt').textContent = alt;
  $('#sheet').hidden = false;
  speak(main, Phrases.cat === 'mine' ? undefined : lang);
}
$('#sheetSpeak').addEventListener('click', () => speak(sheetText));
$('#sheetClose').addEventListener('click', () => { $('#sheet').hidden = true; speechSynthesis?.cancel(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') $('#sheet').hidden = true; });

/* =========================================================
   База жестов (запись образцов)
   ========================================================= */
const Train = {
  sel: 'А', recording: false, samples: [], lastFeat: null,
  words() { try { return JSON.parse(localStorage.getItem('qolday_words')) || ['Сәлем', 'Рақмет', 'Иә', 'Жоқ']; } catch { return []; } },
  saveWords(w) { localStorage.setItem('qolday_words', JSON.stringify(w)); },
  enter() {
    Cam.attach($('[data-slot="train"]'), (f) => this.frame(f));
    this.render();
  },
  frame(f) {
    Cam.showPred(f.label, f.label ? 1 : 0, !f.hand);
    $('#testPred').textContent = f.label || '—';
    if (this.recording && f.hand && f.feat) this.samples.push(f.feat);
    const hc = $('#handsNow');
    if (hc) hc.textContent = f.hands ? `${f.hands} ${t('tr.hands')}` : '—';
  },
  render() {
    const mk = (box, list) => {
      box.innerHTML = '';
      for (const l of list) {
        const b = document.createElement('button');
        const n = Model.myCount(l);
        const c = Model.useShared ? Model.communityCount(l) : 0;
        b.className = 'lt' + (l === this.sel ? ' sel' : '') + (n ? ' has' : c ? ' com' : '');
        b.innerHTML = `<span></span><span class="n">${n || (c ? '★' : '')}</span>`;
        b.firstChild.textContent = l;
        b.onclick = () => { this.sel = l; this.render(); };
        box.append(b);
      }
    };
    mk($('#letters'), ALPHABET);
    const extra = Model.labels().filter((l) => !ALPHABET.includes(l) && !this.words().includes(l));
    mk($('#words'), [...this.words(), ...extra]);
    const lab = $('#recLabel');
    lab.textContent = this.sel;
    lab.classList.toggle('small-word', this.sel.length > 2);
    $('#recCount').textContent = Model.myCount(this.sel);
    $('#comCount').textContent = Model.communityCount(this.sel);
    $('#comRow').hidden = !Model.useShared;
    $('#totalCount').textContent = Model.myTotal();
    $('#trainAcct').hidden = !!Model.user;
  },
  async record() {
    if (this.recording) return;
    if (!Cam.running) { await Cam.start(); if (!Cam.running) return; }
    const btn = $('#recBtn');
    btn.disabled = true;
    for (let i = 3; i > 0; i--) {
      $('span', btn).textContent = `${t('tr.get')}… ${i}`;
      await sleep(700);
    }
    btn.classList.add('on');
    $('span', btn).textContent = t('tr.recording');
    this.samples = [];
    this.recording = true;
    const T = 3000, t0 = performance.now();
    await new Promise((res) => {
      const tick = () => {
        const p = (performance.now() - t0) / T;
        $('#recBar').style.width = `${Math.min(100, p * 100)}%`;
        if (p >= 1) res(); else requestAnimationFrame(tick);
      };
      tick();
    });
    this.recording = false;
    // жест одной или двумя руками — как было в большинстве кадров; кадры с другим числом рук отбрасываем
    const n2 = this.samples.filter((f) => handsOf(f) === 2).length;
    const nh = n2 * 2 > this.samples.length ? 2 : 1;
    // не больше 30 кадров за запись, равномерно
    const s = this.samples.filter((f) => handsOf(f) === nh);
    const step = Math.max(1, s.length / 30);
    const picked = [];
    for (let i = 0; i < s.length; i += step) picked.push(s[Math.floor(i)]);
    if (picked.length) {
      Model.add(this.sel, picked);
      toast(`${t('tr.saved')}: ${this.sel} +${picked.length} · ${nh} ${t('tr.hands')}`);
    } else {
      toast(t('cam.noHand'));
    }
    btn.disabled = false;
    btn.classList.remove('on');
    $('span', btn).textContent = t('tr.record');
    $('#recBar').style.width = '0';
    this.render();
  },
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
$('#recBtn').addEventListener('click', () => Train.record());
$('#delBtn').addEventListener('click', async () => {
  if (!Model.myCount(Train.sel) || !confirm(t('tr.confirmDel'))) return;
  const p = Model.remove(Train.sel);
  Train.render();
  try { await p; } catch (err) { toast(String(err.message || err)); }
});
$('#wordForm').addEventListener('submit', (e) => {
  e.preventDefault();
  const v = $('#wordInput').value.trim();
  if (!v) return;
  const w = Train.words();
  if (!w.includes(v)) { w.push(v); Train.saveWords(w); }
  Train.sel = v;
  $('#wordInput').value = '';
  Train.render();
});
$('#expBtn').addEventListener('click', () => {
  // выгружаем только свои записи
  const data = {};
  if (Model.user) for (const d of Model.mine.values()) (data[d.label] ||= []).push(...d.feats);
  else Object.assign(data, Model.local);
  const blob = new Blob([JSON.stringify({ app: 'qolday', v: 1, data, words: Train.words() })], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `qolday-dataset-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
});
$('#impFile').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  try {
    const j = JSON.parse(await f.text());
    const data = j.data || j;
    let n = 0;
    for (const [l, arr] of Object.entries(data)) {
      if (!Array.isArray(arr)) continue;
      const ok = arr.filter((x) => Array.isArray(x) && (x.length === 63 || x.length === 129) && x.every(Number.isFinite));
      for (let i = 0; i < ok.length; i += 30) Model.add(l.slice(0, 24), ok.slice(i, i + 30));
      n += ok.length;
    }
    if (Array.isArray(j.words)) Train.saveWords([...new Set([...Train.words(), ...j.words])]);
    Train.render();
    toast(`${t('tr.imported')}: ${n}`);
  } catch (err) {
    toast(String(err.message || err));
  }
  e.target.value = '';
});

/* =========================================================
   Аккаунт и общая база
   ========================================================= */
const Acct = {
  mode: 'signin', // signin | signup
  cloudOk: false,
  open() { this.render(); $('#acct').hidden = false; },
  close() { $('#acct').hidden = true; $('#acctErr').textContent = ''; },
  err(e) {
    const code = e?.code || '';
    const key = {
      'auth/invalid-credential': 'err.cred', 'auth/wrong-password': 'err.cred', 'auth/user-not-found': 'err.cred',
      'auth/invalid-login-credentials': 'err.cred', 'auth/email-already-in-use': 'err.exists',
      'auth/weak-password': 'err.weak', 'auth/invalid-email': 'err.email', 'auth/missing-password': 'err.weak',
      'auth/popup-closed-by-user': 'err.popup', 'auth/network-request-failed': 'err.net',
      'auth/too-many-requests': 'err.many',
    }[code];
    $('#acctErr').textContent = key ? t(key) : `${t('err.other')} ${code || e?.message || ''}`;
  },
  render() {
    const u = Model.user;
    $('#acctGuest').hidden = !!u;
    $('#acctUser').hidden = !u;
    $('#acctOffline').hidden = this.cloudOk;
    const btn = $('#acctBtn');
    if (u) {
      const name = u.displayName || u.email || '';
      btn.innerHTML = '';
      btn.classList.add('in');
      if (u.photoURL) { const i = new Image(); i.src = u.photoURL; i.alt = ''; i.referrerPolicy = 'no-referrer'; btn.append(i); }
      else btn.textContent = (name[0] || '?').toUpperCase();
      btn.setAttribute('aria-label', name);
      $('#acctName').textContent = u.displayName || '';
      $('#acctEmail').textContent = u.email || '';
      $('#sharedChk').checked = Model.useShared;
      const localN = Object.values(Model.local).reduce((s, a) => s + a.length, 0);
      $('#migrateBtn').hidden = !localN;
      $('#migrateN').textContent = localN;
      $('#myTotal').textContent = Model.myTotal();
    } else {
      btn.classList.remove('in');
      btn.textContent = t('acct.login');
      btn.setAttribute('aria-label', t('acct.login'));
      const up = this.mode === 'signup';
      $('#nameRow').hidden = !up;
      $('#acctSubmit').textContent = t(up ? 'acct.signup' : 'acct.signin');
      $('#acctSwitch').textContent = t(up ? 'acct.toSignin' : 'acct.toSignup');
      $('#acctPass').autocomplete = up ? 'new-password' : 'current-password';
    }
    $('#sharedInfo').textContent = `${t('acct.sharedN')}: ${[...Model.shared.values()].reduce((s, d) => s + d.feats.length, 0)}`;
  },
  async onUser(u) {
    Model.user = u;
    Model.mine = new Map();
    if (u) {
      try {
        for (const d of await Cloud.loadMine(u.uid)) Model.mine.set(d.id, { label: d.label, feats: d.feats });
      } catch (e) { console.error(e); }
      this.close();
    }
    Model.rebuild();
    this.render();
    refreshView();
  },
  async loadShared() {
    try {
      Model.shared = new Map((await Cloud.loadShared()).map((d) => [d.id, d]));
      Model.rebuild();
      this.render();
      refreshView();
    } catch (e) { console.error('shared', e); }
  },
  async migrate() {
    const local = Model.local;
    let n = 0;
    for (const [l, arr] of Object.entries(local)) {
      for (let i = 0; i < arr.length; i += 30) {
        const chunk = arr.slice(i, i + 30);
        const id = Cloud.addSample(Model.user.uid, l, chunk);
        Model.mine.set(id, { label: l, feats: chunk });
        Model.shared.set(id, { uid: Model.user.uid, label: l, feats: chunk });
        n += chunk.length;
      }
    }
    Model.local = {};
    Model.saveLocal();
    Model.rebuild();
    this.render();
    refreshView();
    toast(`${t('acct.migrated')}: ${n}`);
  },
};

$('#acctBtn').addEventListener('click', () => Acct.open());
$('#acctClose').addEventListener('click', () => Acct.close());
$('#acct').addEventListener('click', (e) => { if (e.target.id === 'acct') Acct.close(); });
$('#trainAcct button').addEventListener('click', () => Acct.open());
$('#acctSwitch').addEventListener('click', () => { Acct.mode = Acct.mode === 'signin' ? 'signup' : 'signin'; $('#acctErr').textContent = ''; Acct.render(); });
$('#googleBtn').addEventListener('click', async () => {
  if (!Cloud.ready()) return Acct.err({ code: 'auth/network-request-failed' });
  try { await Cloud.signInGoogle(); } catch (e) { Acct.err(e); }
});
$('#acctForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!Cloud.ready()) return Acct.err({ code: 'auth/network-request-failed' });
  const email = $('#acctEmailIn').value.trim(), pass = $('#acctPass').value;
  const btn = $('#acctSubmit');
  btn.disabled = true;
  try {
    if (Acct.mode === 'signup') await Cloud.signUpEmail($('#acctNameIn').value.trim(), email, pass);
    else await Cloud.signInEmail(email, pass);
    $('#acctPass').value = '';
  } catch (err) { Acct.err(err); }
  btn.disabled = false;
});
$('#forgotBtn').addEventListener('click', async () => {
  const email = $('#acctEmailIn').value.trim();
  if (!email) return Acct.err({ code: 'auth/invalid-email' });
  try { await Cloud.resetPassword(email); $('#acctErr').textContent = t('acct.resetSent'); } catch (e) { Acct.err(e); }
});
$('#logoutBtn').addEventListener('click', async () => { await Cloud.signOut(); Acct.close(); toast(t('acct.bye')); });
$('#sharedChk').addEventListener('change', (e) => { Model.setShared(e.target.checked); Acct.render(); refreshView(); });
$('#migrateBtn').addEventListener('click', () => Acct.migrate());

// перерисовать открытый раздел после загрузки данных из облака
function refreshView() {
  const v = $$('.view').find((x) => !x.hidden)?.dataset.view;
  if (v === 'train') Train.render();
  if (v === 'talk') $('.panel-signer .model-warn').hidden = Model.ready();
  if (v === 'learn') { $('#learnWarn').hidden = Learn.pool().length >= 2; if (!Learn.target) Learn.next(); }
}

/* =========================================================
   Навигация
   ========================================================= */
const CAMERA_VIEWS = { talk: Talk, learn: Learn, train: Train };
function route() {
  const name = (location.hash.replace(/^#\/?/, '') || 'home').split('?')[0];
  const view = $(`[data-view="${name}"]`) ? name : 'home';
  $$('.view').forEach((v) => { v.hidden = v.dataset.view !== view; });
  $$('.nav a').forEach((a) => a.classList.toggle('active', a.dataset.route === view));
  if (CAMERA_VIEWS[view]) {
    CAMERA_VIEWS[view].enter();
    if (!Cam.running && Model.ready()) Cam.start();
    else if (!Cam.running && view === 'train') Cam.start();
  } else {
    Cam.stop();
    if (listening) { listening = false; rec?.stop(); updateMicLabel(); }
  }
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', route);
document.addEventListener('visibilitychange', () => { if (document.hidden && Cam.running) Cam.stop(); });

/* =========================================================
   PWA: установка и офлайн
   ========================================================= */
let deferredPrompt = null;
window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault();
  deferredPrompt = e;
  $('#installBtn').hidden = false;
});
$('#installBtn').addEventListener('click', async () => {
  if (!deferredPrompt) return;
  deferredPrompt.prompt();
  await deferredPrompt.userChoice;
  deferredPrompt = null;
  $('#installBtn').hidden = true;
});
window.addEventListener('appinstalled', () => toast(t('install.ok')));
window.addEventListener('offline', () => toast(t('offline')));
if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => navigator.serviceWorker.register('sw.js').catch(console.error));
}

// для отладки из консоли
window.qolday = { Model, Cam, Talk, Learn, Train, Acct, Cloud, features, features2, canon, cdist };

/* ---------- старт ---------- */
Model.load();
Cam.init();
applyLang();
route();
Acct.render();
// облако: аккаунт и общая база (без интернета — гостевой режим)
Cloud.init((u) => Acct.onUser(u))
  .then(() => { Acct.cloudOk = true; Cloud.setLang(lang); Acct.render(); return Acct.loadShared(); })
  .catch((e) => { console.warn('cloud offline', e); Acct.render(); });
// модель MediaPipe начинаем качать заранее, чтобы камера включалась быстро
setTimeout(() => Cam.loadModel().catch(() => {}), 600);
