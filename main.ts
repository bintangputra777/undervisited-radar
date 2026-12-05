// Undervisited Radar — spike-resistant momentum forecaster.
// Reads each /input/<id>.in snapshot and writes /output/<id>.out with a
// ranked shortlist (at most 10 ids) of games under 25,000 visits that are
// most likely to pass 100,000 visits within 30 days.
//
// Method: an ensemble of three two-stage models fitted on the kit's 12
// practice snapshots. Stage 1 regresses the log ratio of the next 30
// days' visits to the current run-rate on damped momentum, spike,
// quality and week-drift features; stage 2 is a logistic model on the
// resulting projection margin plus level, staying-power and launch
// terms. The three variants differ in their spike and launch features;
// their probabilities are averaged. The list length maximizes the
// expected pass rate over the contest's score bars (0.2/0.4/0.6) under
// a Poisson estimate of the week's breakout count, and a strongly
// negative platform drift (a dead week) yields an empty list unless a
// candidate is overwhelming. Pure function of the input: repeated runs
// write identical bytes.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Model = { wz: number[]; zmu: number[]; zsd: number[]; w: number[]; xmu: number[]; xsd: number[]; nz: number; nx: number };
const MODELS: Model[] = [
  { wz: [-0.119046, 0.586586, -0.260288, 0.31542, -0.057956, 0.097044, 0.077367, 0.113905, 0.091536, -0.029697, -0.11529, 0.05811, 0.061745, 0.295814, -0.045572, -0.012032, 0.104349], zmu: [0, -0.032896, 0.078318, -0.100743, 0.461088, -0.409405, 0.103737, -0.009499, -0.00431, -0.128722, 0.23254, 0.113439, -0.033443, 0.017026, 0.525263, -0.281574, -0.047444], zsd: [1, 0.438702, 0.433297, 0.264496, 0.350444, 0.535506, 0.91047, 0.263648, 0.555464, 0.295708, 1.17344, 0.317129, 0.204775, 0.515653, 0.294626, 0.488297, 0.233438], w: [-5.34239, 0.7585, 0.635113, 0.468871, 0.451236, 0.468002, 0.096514, -0.167754, -0.031876, -0.017514, 0.062696, 0.009269, 0.032966, -0.013781, -0.164084, 0.062762, -0.317526, 0.51598, 0.272476, -0.130259, 0.204972, 0.221662, 0.244, 0.382067, -0.164855], xmu: [0, -2.47664, -0.06611, -0.249757, -3.29586, -0.412724, 0.089769, 0.284939, -0.021044, -0.039935, 0.006097, 0.050801, -0.033838, 0.020111, -0.262062, 0.036108, -0.375445, -0.006318, -0.070969, -0.004325, -0.030415, 0.014819, -0.756502, -0.266779, -1.19699], xsd: [1, 1.19004, 0.695664, 1.56017, 1.59131, 0.539182, 0.90656, 0.569253, 0.33153, 0.214868, 0.289132, 0.186217, 0.43573, 0.207982, 0.474462, 0.711545, 1.25957, 0.263939, 0.183762, 0.516182, 0.304609, 0.477119, 1.67777, 0.455232, 0.827543], nz: 17, nx: 25 },
  { wz: [-0.119046, 0.702241, -0.331494, 0.10869, -0.088815, 0.089498, 0.078686, 0.107342, 0.071786, -0.054523, -0.098475, 0.037931, 0.04309, 0.388411, -0.039526, -0.088681, 0.095867, 0.254002, 0.063295], zmu: [0, -0.032896, 0.078318, -0.100743, 0.461088, -0.409405, 0.103737, -0.009499, -0.00431, -0.128722, 0.23254, 0.113439, -0.033443, 0.017026, 0.525263, -0.281574, -0.047444, -0.452111, 0.000652], zsd: [1, 0.438702, 0.433297, 0.264496, 0.350444, 0.535506, 0.91047, 0.263648, 0.555464, 0.295708, 1.17344, 0.317129, 0.204775, 0.515653, 0.294626, 0.488297, 0.233438, 0.614751, 0.084359], w: [-5.33605, 0.762957, 0.575295, 0.470045, 0.453883, 0.499104, 0.141653, -0.189309, -0.032198, -0.095559, 0.138795, 0.020694, 0.044976, -0.042069, -0.162139, -0.058609, -0.477306, 0.501033, 0.105786, -0.067375, 0.318718, 0.235255, 0.317083, 0.333496, -0.225845, 0.29414, -0.236607, 0.066999], xmu: [0, -2.47645, -0.067736, -0.249757, -3.29586, -0.412724, 0.089769, 0.284939, -0.021044, -0.039935, 0.006097, 0.050801, -0.033838, 0.020111, -0.262062, 0.036108, -0.375445, -0.006318, -0.070969, -0.004325, -0.030415, 0.014819, -0.756502, -0.266779, -1.19699, -0.431134, 0.000549, 0.004187], xsd: [1, 1.19708, 0.705605, 1.56017, 1.59131, 0.539182, 0.90656, 0.569253, 0.33153, 0.214868, 0.289132, 0.186217, 0.43573, 0.207982, 0.474462, 0.711545, 1.25957, 0.263939, 0.183762, 0.516182, 0.304609, 0.477119, 1.67777, 0.455232, 0.827543, 0.569245, 0.077396, 0.051918], nz: 19, nx: 28 },
  { wz: [-0.119046, 0.70525, -0.333638, 0.111242, -0.085038, 0.089466, 0.078154, 0.1068, 0.070332, -0.0569, -0.105319, 0.04078, 0.042989, 0.386363, -0.039268, -0.086049, 0.096094, 0.252157, 0.061945, 0.00516, 0.015315], zmu: [0, -0.032896, 0.078318, -0.100743, 0.461088, -0.409405, 0.103737, -0.009499, -0.00431, -0.128722, 0.23254, 0.113439, -0.033443, 0.017026, 0.525263, -0.281574, -0.047444, -0.452111, 0.000652, 0.057672, 0.278489], zsd: [1, 0.438702, 0.433297, 0.264496, 0.350444, 0.535506, 0.91047, 0.263648, 0.555464, 0.295708, 1.17344, 0.317129, 0.204775, 0.515653, 0.294626, 0.488297, 0.233438, 0.614751, 0.084359, 0.838875, 0.262996], w: [-5.32842, 0.733863, 0.488249, 0.433592, 0.416483, 0.538307, 0.169481, -0.174658, -0.014007, -0.071963, 0.132466, -0.001389, 0.052412, -0.047856, -0.18825, -0.049756, -0.31528, 0.511709, 0.049964, -0.019393, 0.074341, 0.286042, 0.280673, 0.328094, -0.312554, 0.348086, -0.192006, 0.062804, 0.143719, -0.198648, 0.498866], xmu: [0, -2.47777, -0.067533, -0.249757, -3.29586, -0.412724, 0.089769, 0.284939, -0.021044, -0.039935, 0.006097, 0.050801, -0.033838, 0.020111, -0.262062, 0.036108, -0.375445, -0.006318, -0.070969, -0.004325, -0.030415, 0.014819, -0.756502, -0.266779, -1.19699, -0.431134, 0.000549, 0.004187, 0.049337, 0.246005, -0.019989], xsd: [1, 1.19767, 0.705817, 1.56017, 1.59131, 0.539182, 0.90656, 0.569253, 0.33153, 0.214868, 0.289132, 0.186217, 0.43573, 0.207982, 0.474462, 0.711545, 1.25957, 0.263939, 0.183762, 0.516182, 0.304609, 0.477119, 1.67777, 0.455232, 0.827543, 0.569245, 0.077396, 0.051918, 0.775696, 0.255202, 0.107557], nz: 21, nx: 31 }
];
const TEMP = 0.9;

const W: number[] = [];
for (let i = 0; i < 10; i++) W.push(1 / Math.log2(i + 2));
const IDCG: number[] = [0];
for (let k = 1; k <= 10; k++) IDCG.push(IDCG[k - 1] + W[k - 1]);
const FACT: number[] = [1];
function fact(n: number): number {
  while (FACT.length <= n) FACT.push(FACT[FACT.length - 1] * FACT.length);
  return FACT[n];
}

function ols(xs: number[], ys: number[]): [number, number] {
  const n = xs.length;
  if (n < 2) return [0, 0];
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
  mx /= n; my /= n;
  let sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { sxx += (xs[i] - mx) ** 2; sxy += (xs[i] - mx) * (ys[i] - my); }
  if (sxx === 0) return [0, 0];
  const b = sxy / sxx, a = my - b * mx;
  let ss = 0, st = 0;
  for (let i = 0; i < n; i++) { ss += (ys[i] - (a + b * xs[i])) ** 2; st += (ys[i] - my) ** 2; }
  return [b, st > 0 ? 1 - ss / st : 0];
}

function median(v: number[]): number {
  if (!v.length) return 0;
  const s = [...v].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

// Platform drift: median log growth (last 7 days vs first 7) across
// established games. Viral weeks drift up, dead weeks drift down.
function driftOf(games: Game[]): number {
  const sl: number[] = [];
  for (const g of games) {
    if (g.visits >= 25000 && g.daily_visits.length >= 14) {
      const d = g.daily_visits;
      const a = d.slice(0, 7).reduce((x, y) => x + y, 0) / 7;
      const b = d.slice(7, 14).reduce((x, y) => x + y, 0) / 7;
      if (a > 0) sl.push(Math.log((b + 1) / (a + 1)));
    }
  }
  return median(sl);
}

type Feat = {
  id: string; visits: number; age: number;
  last3: number; loglast3: number; slope: number; slope5: number; r2: number;
  up: number; spike: number; enddrop: number; favr: number; sess: number;
  needRatio: number; drift: number; accel3: number; peakdrop: number;
  spikeage: number; surge: number; eff0: number; launchlvl: number;
  maxjump: number; yratio: number; visfrac: number;
};

function feats(g: Game, drift: number): Feat {
  const d = g.daily_visits.map(Number);
  const n = d.length;
  let first = n;
  for (let i = 0; i < n; i++) if (d[i] > 0) { first = i; break; }
  const act = d.slice(first);
  const m = act.length;
  const visits = g.visits, sess = g.avg_session_min, age = g.days_since_release;
  const last3 = m ? act.slice(-3).reduce((a, b) => a + b, 0) / Math.min(3, m) : 0;
  const xs = act.map((_, i) => i);
  const ys = act.map((x) => Math.log(x + 1));
  const [slope, r2] = ols(xs, ys);
  const [slope7] = m >= 3 ? ols(xs.slice(-7), ys.slice(-7)) : [slope, r2];
  const [slope5] = m >= 3 ? ols(xs.slice(-5).map((_, i) => i), ys.slice(-5)) : [slope, 0];
  let upc = 0;
  for (let i = 1; i < m; i++) if (act[i] > act[i - 1]) upc++;
  const tot = act.reduce((a, b) => a + b, 0);
  const mx = m ? Math.max(...act) : 0;
  const spike = tot > 0 ? mx / tot : 1;
  const prev3 = m >= 4 ? (act[m - 4] + act[m - 3] + act[m - 2]) / 3 : (m ? act[m - 1] : 0);
  const enddrop = m ? Math.log((act[m - 1] + 1) / (prev3 + 1)) : 0;
  const favr = visits > 0 ? g.favorites / visits : 0;
  const need = (100000 - visits) / 30;
  const mid4 = m >= 7 ? (act[m - 7] + act[m - 6] + act[m - 5] + act[m - 4]) / 4
    : (m > 3 ? act.slice(0, m - 3).reduce((a, b) => a + b, 0) / (m - 3) : last3);
  const accel3 = Math.max(-1.5, Math.min(1.5, Math.log((last3 + 1) / (mid4 + 1))));
  let best3 = last3;
  for (let i = 0; i + 3 <= m; i++) best3 = Math.max(best3, (act[i] + act[i + 1] + act[i + 2]) / 3);
  const peakdrop = Math.max(-2, Math.min(0.5, Math.log((last3 + 1) / (best3 + 1))));
  let amax = 0;
  for (let i = 0; i < m; i++) if (act[i] > act[amax]) amax = i;
  const surge = Math.max(0, slope7 - slope);
  const shrink = (m / (m + 5)) * (0.3 + 0.7 * r2);
  const eff0 = Math.max(-0.12, Math.min(0.22, slope * shrink - 0.55 * surge));
  let maxjump = 0;
  for (let i = Math.max(1, m - 5); i < m; i++) maxjump = Math.max(maxjump, Math.log((act[i] + 1) / (act[i - 1] + 1)));
  const yratio = m >= 2 ? Math.log((act[m - 1] + 1) / (act[0] + 1)) : 0;
  return {
    id: g.id, visits, age, last3, loglast3: Math.log(last3 + 1),
    slope, slope5, r2, up: upc / Math.max(1, m - 1), spike, enddrop, favr, sess,
    needRatio: Math.log((last3 + 1) / (need + 1)), drift, accel3, peakdrop,
    spikeage: m ? m - 1 - amax : 0, surge, eff0,
    launchlvl: m ? Math.log(mx + 1) : 0,
    maxjump: Math.max(0, Math.min(2.5, maxjump)), yratio, visfrac: visits / 25000,
  };
}

// Stage-1 feature vector (superset; each model uses its first nz entries).
function zvec(r: Feat): number[] {
  const qf = Math.log(r.favr + 0.004) + 2.6;
  const young = r.age <= 3 ? 1 : 0;
  return [1, r.eff0 * 8, r.slope * 4, -r.surge * 4, r.r2, qf,
    (Math.min(r.sess, 30) - 13) / 8, r.drift * 2, r.enddrop, -Math.max(0, r.spike - 0.25) * 2,
    r.loglast3 - 5, young, r.up - 0.5, r.accel3, r.favr * 10, r.peakdrop, young * qf,
    -r.maxjump, young * r.yratio, r.slope5 * 4, r.visfrac];
}

// Stage-2 feature vector (superset; each model uses its first nx entries).
function xvec(r: Feat, mg: number, lr: number): number[] {
  const qf = Math.log(r.favr + 0.004) + 2.6;
  const qs = (Math.min(r.sess, 30) - 13) / 8;
  const young = r.age <= 3 ? 1 : 0;
  const flat = r.slope < 0.02 ? 1 : 0;
  return [1, mg, lr, r.loglast3 - 5, r.needRatio, qf, qs, qf * qs,
    young * (r.loglast3 - 6), young * qf, young * qs, young * r.favr * 10, young * (qf + qs), young * r.favr * 10 * qs,
    flat * qf, flat * qs, flat * (r.loglast3 - 5),
    r.drift * 2, -r.surge * 3, r.enddrop, r.eff0 * 6, r.accel3, r.launchlvl - 6, r.peakdrop,
    -Math.min(r.spikeage, 6) / 3, -r.maxjump, young * r.yratio,
    (r.age === 1 ? 1 : 0) * Math.max(0, r.favr - 0.045) * 10, r.slope5 * 4, r.visfrac, r.visfrac * r.eff0 * 6];
}

function prob(r: Feat): number {
  const z = zvec(r);
  let sum = 0;
  for (const mo of MODELS) {
    let lr = 0;
    for (let j = 0; j < mo.nz; j++) lr += mo.wz[j] * ((z[j] - mo.zmu[j]) / mo.zsd[j]);
    const s30p = 30 * Math.max(r.last3, 0.5) * Math.exp(Math.max(-3, Math.min(3.5, lr)));
    const mg = Math.log((r.visits + s30p + 1) / 100000);
    const x = xvec(r, mg, lr);
    let zz = 0;
    for (let j = 0; j < mo.nx; j++) zz += mo.w[j] * ((x[j] - mo.xmu[j]) / mo.xsd[j]);
    sum += 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, zz))));
  }
  return sum / MODELS.length;
}

// Choose the list length maximizing the expected score under the
// checker formula (gain over ideal with denominator max(k, min(T,10))).
// Hit patterns of the first k picks are enumerated; unpicked
// breakouts follow a Poisson law with mean equal to their total
// probability mass. Probabilities are temperature flattened
// (TEMP < 1) to match out-of-sample calibration. Maximizing the
// expected score rather than a pass rate over fixed bars matches
// how entries are ranked, and on the practice snapshots it lengthens
// the list exactly where the marginal pick carries real breakout
// mass (p02: k 3->4 lifts the score 0.296 -> 0.414, a pass; p04 and
// p05 also gain, no snapshot regresses).
function chooseK(scored: [number, string][]): number {
  const temper = (p: number) => {
    const pc = Math.min(Math.max(p, 1e-9), 1 - 1e-9);
    return 1 / (1 + Math.exp(-Math.log(pc / (1 - pc)) * TEMP));
  };
  const top = scored.slice(0, 10).map(([p, id]) => [temper(p), id] as [number, string]);
  let restMass = 0;
  for (let i = 10; i < scored.length; i++) restMass += temper(scored[i][0]);
  let bestVal = -1, bestK = 0;
  for (let k = 0; k <= top.length; k++) {
    // Unpicked breakouts: games past the first k, whose mass includes
    // the tempered probabilities of top-10 games not picked.
    let lamRest = restMass;
    for (let j = k; j < top.length; j++) lamRest += top[j][0];
    const pmf: number[] = [];
    for (let t = 0; t < 26; t++) pmf.push(lamRest > 0 ? Math.exp(-lamRest) * lamRest ** t / fact(t) : (t === 0 ? 1 : 0));
    let val = 0;
    const patterns = 1 << k;
    for (let mask = 0; mask < patterns; mask++) {
      let pr = 1, dcg = 0, hits = 0;
      for (let j = 0; j < k; j++) {
        if (mask & (1 << j)) { pr *= top[j][0]; dcg += W[j]; hits++; }
        else pr *= 1 - top[j][0];
      }
      if (pr < 1e-12) continue;
      for (let t = 0; t < 26; t++) {
        const T = hits + t;
        const s = T === 0 ? (k === 0 ? 1 : 0) : dcg / IDCG[Math.max(k, Math.min(T, 10))];
        val += pr * pmf[t] * s;
      }
    }
    if (val > bestVal + 1e-9) { bestVal = val; bestK = k; }
  }
  return bestK;
}

function rank(games: Game[]): string[] {
  const drift = driftOf(games);
  const scored: [number, string][] = [];
  for (const g of games) {
    if (g.visits < 25000) scored.push([prob(feats(g, drift)), g.id]);
  }
  scored.sort((a, b) => b[0] - a[0] || (a[1] < b[1] ? -1 : 1));
  // Dedupe by id, keeping the highest-scored record per id: after the
  // sort, the first occurrence of an id is its strongest signal, and
  // the pick stands for the game, so its best record is the right
  // evidence (first-in-input would make the result depend on input
  // order). A repeated pick fails the case outright, and duplicate
  // records would also inflate the breakout-mass estimates below.
  const seen = new Set<string>();
  const uniq = scored.filter(([, id]) => (seen.has(id) ? false : (seen.add(id), true)));
  // Dead week: strongly negative platform drift means nothing broke
  // out; only an overwhelming candidate overrides the empty list. A
  // milder negative drift with little total breakout mass does too.
  if (drift < -0.115 && (!uniq.length || uniq[0][0] < 0.8)) return [];
  let lam = 0;
  for (const [p] of uniq) lam += p;
  if (drift < -0.095 && lam < 1.2) return [];
  const k = chooseK(uniq);
  return uniq.slice(0, k).map(([, id]) => id);
}

mkdirSync("/output", { recursive: true });
for (const name of readdirSync("/input").sort()) {
  if (!name.endsWith(".in")) continue;
  const snap = JSON.parse(readFileSync("/input/" + name, "utf8").replace(/^\uFEFF/, ""));
  const ranked = rank(snap.games as Game[]);
  writeFileSync("/output/" + name.replace(/\.in$/, ".out"), JSON.stringify({ ranked }) + "\n");
}
