// Rubik's cube solver for make.fun bounty "Build the best Rubik's Cube solver".
// Single-file, no dependencies, Node 22 (erasable TS syntax only).
// Reads /input/<id>/cube.txt (or ./input), writes /output/<id>/solution.txt.
// Algorithm: Kociemba two-phase with program-generated move/pruning tables,
// multi-phase-1 enumeration, 24 whole-cube rotation variants + inverse variants,
// deterministic node budgets (so two runs produce byte-identical output).

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Facelet geometry (same construction as tools/sim.mjs)
// ---------------------------------------------------------------------------
const FACE_LETTERS = 'URFDLB'; // face index 0..5 -> U R F D L B
const FRAMES: number[][][] = [
  // U
  [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
  // R
  [[1, 0, 0], [0, 0, -1], [0, -1, 0]],
  // F
  [[0, 0, 1], [1, 0, 0], [0, -1, 0]],
  // D
  [[0, -1, 0], [1, 0, 0], [0, 0, -1]],
  // L
  [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
  // B
  [[0, 0, -1], [-1, 0, 0], [0, -1, 0]],
];

const FPOS: number[][] = [];
const FNRM: number[][] = [];
const IDX_BY_KEY = new Map<string, number>();
for (let f = 0; f < 6; f++) {
  const fr = FRAMES[f];
  const n = fr[0], right = fr[1], down = fr[2];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const pos = [0, 1, 2].map((a) => n[a] + right[a] * (c - 1) + down[a] * (r - 1));
      FPOS.push(pos);
      FNRM.push([n[0], n[1], n[2]]);
      IDX_BY_KEY.set(pos.join(',') + '|' + n.join(','), FPOS.length - 1);
    }
  }
}

function rotNeg90(v: number[], n: number[]): number[] {
  const cx = n[1] * v[2] - n[2] * v[1];
  const cy = n[2] * v[0] - n[0] * v[2];
  const cz = n[0] * v[1] - n[1] * v[0];
  const d = n[0] * v[0] + n[1] * v[1] + n[2] * v[2];
  return [n[0] * d - cx, n[1] * d - cy, n[2] * d - cz];
}

// perm[i] = index the sticker at i moves to.
function buildLayerPerm(face: number): Int32Array {
  const n = FRAMES[face][0];
  const perm = new Int32Array(54);
  for (let i = 0; i < 54; i++) {
    const p = FPOS[i];
    if (p[0] * n[0] + p[1] * n[1] + p[2] * n[2] === 1) {
      const np = rotNeg90(p, n);
      const nn = rotNeg90(FNRM[i], n);
      perm[i] = IDX_BY_KEY.get(np.join(',') + '|' + nn.join(',')) as number;
    } else {
      perm[i] = i;
    }
  }
  return perm;
}

function buildRotPerm(axis: number[], times: number): Int32Array {
  // rotate whole cube by -90deg about axis, `times` times
  const perm = new Int32Array(54);
  for (let i = 0; i < 54; i++) {
    let np = FPOS[i];
    let nn = FNRM[i];
    for (let k = 0; k < times; k++) {
      np = rotNeg90(np, axis);
      nn = rotNeg90(nn, axis);
    }
    perm[i] = IDX_BY_KEY.get(np.join(',') + '|' + nn.join(',')) as number;
  }
  return perm;
}

function composePerm(a: Int32Array, b: Int32Array): Int32Array {
  // apply a, then b
  const out = new Int32Array(54);
  for (let i = 0; i < 54; i++) out[i] = b[a[i]];
  return out;
}

function applyPermStr(s: string, perm: Int32Array): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = s[i];
  return out.join('');
}

const MOVE_PERM: Int32Array[] = [];
for (let f = 0; f < 6; f++) MOVE_PERM.push(buildLayerPerm(f));
const SOLVED_STR = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';

// 24 whole-cube rotations, generated as the closure of x- and y- quarter turns.
interface Rotation {
  perm: Int32Array;
  faceMap: Int32Array; // faceMap[g] = face that face g's centre moves to
  invFaceMap: Int32Array;
}
function buildRotations(): Rotation[] {
  const identity = new Int32Array(54);
  for (let i = 0; i < 54; i++) identity[i] = i;
  const gens = [buildRotPerm([1, 0, 0], 1), buildRotPerm([0, 1, 0], 1)];
  const seen = new Map<string, Int32Array>();
  seen.set(identity.join(','), identity);
  const queue: Int32Array[] = [identity];
  while (queue.length > 0) {
    const cur = queue.pop() as Int32Array;
    for (const g of gens) {
      for (const cand of [composePerm(cur, g), composePerm(g, cur)]) {
        const key = cand.join(',');
        if (!seen.has(key)) {
          seen.set(key, cand);
          queue.push(cand);
        }
      }
    }
  }
  const rots: Rotation[] = [];
  for (const perm of seen.values()) {
    const faceMap = new Int32Array(6);
    const invFaceMap = new Int32Array(6);
    for (let f = 0; f < 6; f++) {
      const dest = perm[f * 9 + 4];
      faceMap[f] = (dest / 9) | 0;
    }
    for (let f = 0; f < 6; f++) invFaceMap[faceMap[f]] = f;
    rots.push({ perm, faceMap, invFaceMap });
  }
  // identity first, then rotations that move the U/D axis, then the rest
  rots.sort((a, b) => {
    const score = (r: Rotation) =>
      (r.faceMap[0] === 0 && r.faceMap[3] === 3 ? 2 : 0) +
      (r.perm.every((v, i) => v === i) ? -10 : 0);
    return score(a) - score(b);
  });
  return rots;
}
const ROTATIONS = buildRotations();

// ---------------------------------------------------------------------------
// Cubie model
// corners: URF UFL ULB UBR DFR DLF DBL DRB (0..7)
// edges:   UR UF UL UB DR DF DL DB FR FL BL BR (0..11)
// ---------------------------------------------------------------------------
const CORNER_FACELET: number[][] = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET: number[][] = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];

interface Cubie {
  cp: Int8Array;
  co: Int8Array;
  ep: Int8Array;
  eo: Int8Array;
}

function identityCubie(): Cubie {
  const cp = new Int8Array(8);
  const ep = new Int8Array(12);
  for (let i = 0; i < 8; i++) cp[i] = i;
  for (let i = 0; i < 12; i++) ep[i] = i;
  return { cp, co: new Int8Array(8), ep, eo: new Int8Array(12) };
}

function extractCubie(s: string): Cubie {
  const c = identityCubie();
  for (let i = 0; i < 8; i++) {
    const letters = [
      s[CORNER_FACELET[i][0]],
      s[CORNER_FACELET[i][1]],
      s[CORNER_FACELET[i][2]],
    ];
    for (let j = 0; j < 8; j++) {
      const home = [
        FACE_LETTERS[(CORNER_FACELET[j][0] / 9) | 0],
        FACE_LETTERS[(CORNER_FACELET[j][1] / 9) | 0],
        FACE_LETTERS[(CORNER_FACELET[j][2] / 9) | 0],
      ];
      let found = false;
      for (let k = 0; k < 3; k++) {
        if (
          letters[k] === home[0] &&
          letters[(k + 1) % 3] === home[1] &&
          letters[(k + 2) % 3] === home[2]
        ) {
          c.cp[i] = j;
          c.co[i] = k;
          found = true;
          break;
        }
      }
      if (found) break;
    }
  }
  for (let i = 0; i < 12; i++) {
    const letters = [s[EDGE_FACELET[i][0]], s[EDGE_FACELET[i][1]]];
    for (let j = 0; j < 12; j++) {
      const home = [
        FACE_LETTERS[(EDGE_FACELET[j][0] / 9) | 0],
        FACE_LETTERS[(EDGE_FACELET[j][1] / 9) | 0],
      ];
      if (letters[0] === home[0] && letters[1] === home[1]) {
        c.ep[i] = j;
        c.eo[i] = 0;
        break;
      }
      if (letters[0] === home[1] && letters[1] === home[0]) {
        c.ep[i] = j;
        c.eo[i] = 1;
        break;
      }
    }
  }
  return c;
}

// out = a followed by b (Kociemba multiply convention)
function cubieMultiply(a: Cubie, b: Cubie, out: Cubie): void {
  for (let i = 0; i < 8; i++) {
    out.cp[i] = a.cp[b.cp[i]];
    out.co[i] = (a.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    out.ep[i] = a.ep[b.ep[i]];
    out.eo[i] = (a.eo[b.ep[i]] + b.eo[i]) % 2;
  }
}

function cubieToFacelets(c: Cubie): string {
  const out = new Array<string>(54);
  for (let f = 0; f < 6; f++) out[f * 9 + 4] = FACE_LETTERS[f];
  for (let i = 0; i < 8; i++) {
    const j = c.cp[i];
    const o = c.co[i];
    for (let t = 0; t < 3; t++) {
      out[CORNER_FACELET[i][(t + o) % 3]] =
        FACE_LETTERS[(CORNER_FACELET[j][t] / 9) | 0];
    }
  }
  for (let i = 0; i < 12; i++) {
    const j = c.ep[i];
    const o = c.eo[i];
    for (let t = 0; t < 2; t++) {
      out[EDGE_FACELET[i][(t + o) % 2]] =
        FACE_LETTERS[(EDGE_FACELET[j][t] / 9) | 0];
    }
  }
  return out.join('');
}

function cubieInverse(a: Cubie): Cubie {
  const inv = identityCubie();
  for (let i = 0; i < 8; i++) inv.cp[a.cp[i]] = i;
  for (let i = 0; i < 12; i++) inv.ep[a.ep[i]] = i;
  for (let i = 0; i < 8; i++) inv.co[i] = (3 - a.co[inv.cp[i]]) % 3;
  for (let i = 0; i < 12; i++) inv.eo[i] = a.eo[inv.ep[i]];
  return inv;
}

function cubieIsIdentity(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// 18 moves: index = face*3 + (power-1), power 1=CW, 2=half, 3=CCW
const MOVE_CUBIES: Cubie[] = [];
for (let f = 0; f < 6; f++) {
  const quarter = extractCubie(applyPermStr(SOLVED_STR, MOVE_PERM[f]));
  const half = identityCubie();
  cubieMultiply(quarter, quarter, half);
  const ccw = identityCubie();
  cubieMultiply(half, quarter, ccw);
  MOVE_CUBIES.push(quarter, half, ccw);
}
// flat move tables for fast application
const M_CP = new Int8Array(18 * 8);
const M_CO = new Int8Array(18 * 8);
const M_EP = new Int8Array(18 * 12);
const M_EO = new Int8Array(18 * 12);
for (let m = 0; m < 18; m++) {
  M_CP.set(MOVE_CUBIES[m].cp, m * 8);
  M_CO.set(MOVE_CUBIES[m].co, m * 8);
  M_EP.set(MOVE_CUBIES[m].ep, m * 12);
  M_EO.set(MOVE_CUBIES[m].eo, m * 12);
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push([]);
  for (let k = 0; k <= 12; k++) {
    BINOM[n].push(
      k > n ? 0 : k === 0 || k === n ? 1 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]
    );
  }
}

function twistCoord(co: Int8Array): number {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + co[i];
  return v;
}
function flipCoord(eo: Int8Array): number {
  let v = 0;
  for (let i = 0; i < 11; i++) v = v * 2 + eo[i];
  return v;
}
function sliceCoord(ep: Int8Array): number {
  let v = 0;
  let k = 0;
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) {
      v += BINOM[i][k + 1];
      k++;
    }
  }
  return v;
}
const SLICE_GOAL = 494; // slice edges exactly at positions 8..11
function permCoord8(p: Int8Array): number {
  // factorial number of the first 8 entries (a permutation of 0..7)
  let v = 0;
  for (let i = 0; i < 8; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 8; j++) if (p[j] < p[i]) cnt++;
    v += cnt * FACT[7 - i];
  }
  return v;
}
function slicePermCoord(ep: Int8Array): number {
  let v = 0;
  for (let i = 0; i < 4; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 4; j++) if (ep[8 + j] < ep[8 + i]) cnt++;
    v += cnt * FACT[3 - i];
  }
  return v;
}

// Decoders: coordinate -> representative cubie
function twistCubie(v: number): Cubie {
  const c = identityCubie();
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    c.co[i] = v % 3;
    sum += c.co[i];
    v = (v / 3) | 0;
  }
  c.co[7] = (3 - (sum % 3)) % 3;
  return c;
}
function flipCubie(v: number): Cubie {
  const c = identityCubie();
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    c.eo[i] = v % 2;
    sum += c.eo[i];
    v >>= 1;
  }
  c.eo[11] = sum % 2;
  return c;
}
function sliceCubie(v: number): Cubie {
  const c = identityCubie();
  const pos: number[] = [];
  let rem = v;
  let maxP = 11;
  for (let k = 4; k >= 1; k--) {
    let p = maxP;
    while (BINOM[p][k] > rem) p--;
    pos.push(p);
    rem -= BINOM[p][k];
    maxP = p - 1;
  }
  pos.reverse(); // ascending p1..p4
  const ep = new Int8Array(12).fill(-1);
  for (let k = 0; k < 4; k++) ep[pos[k]] = 8 + k;
  let next = 0;
  for (let i = 0; i < 12; i++) if (ep[i] < 0) ep[i] = next++;
  c.ep = ep;
  return c;
}
function perm8Cubie(v: number, target: 'cp' | 'ep'): Cubie {
  const c = identityCubie();
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  const out = new Int8Array(8);
  let rem = v;
  for (let i = 0; i < 8; i++) {
    const f = FACT[7 - i];
    const idx = (rem / f) | 0;
    rem -= idx * f;
    out[i] = avail.splice(idx, 1)[0];
  }
  if (target === 'cp') {
    c.cp = out;
  } else {
    const ep = new Int8Array(12);
    for (let i = 0; i < 8; i++) ep[i] = out[i];
    for (let i = 0; i < 4; i++) ep[8 + i] = 8 + i;
    c.ep = ep;
  }
  return c;
}
function slicePermCubie(v: number): Cubie {
  const c = identityCubie();
  const avail = [8, 9, 10, 11];
  let rem = v;
  for (let i = 0; i < 4; i++) {
    const f = FACT[3 - i];
    const idx = (rem / f) | 0;
    rem -= idx * f;
    c.ep[8 + i] = avail.splice(idx, 1)[0];
  }
  return c;
}

// Coordinate move tables (flat, [coord*18 + move] or [coord*10 + p2idx])
function buildCoordTable(
  size: number,
  decode: (v: number) => Cubie,
  encode: (c: Cubie) => number,
  moves: number[]
): Int32Array {
  const table = new Int32Array(size * moves.length);
  const tmp = identityCubie();
  for (let v = 0; v < size; v++) {
    const rep = decode(v);
    for (let mi = 0; mi < moves.length; mi++) {
      cubieMultiply(rep, MOVE_CUBIES[moves[mi]], tmp);
      table[v * moves.length + mi] = encode(tmp);
    }
  }
  return table;
}

const ALL_MOVES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
// phase-2 moves: U,U2,U', R2, F2, D,D2,D', L2, B2
const P2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const P2_SET = new Set(P2_MOVES);

const twistMove = buildCoordTable(2187, twistCubie, (c) => twistCoord(c.co), ALL_MOVES);
const flipMove = buildCoordTable(2048, flipCubie, (c) => flipCoord(c.eo), ALL_MOVES);
const sliceMove = buildCoordTable(495, sliceCubie, (c) => sliceCoord(c.ep), ALL_MOVES);
const cornerMove = buildCoordTable(40320, (v) => perm8Cubie(v, 'cp'), (c) => permCoord8(c.cp), ALL_MOVES);
const edgeMoveP2 = buildCoordTable(40320, (v) => perm8Cubie(v, 'ep'), (c) => permCoord8(c.ep), P2_MOVES);
const slicePermMoveP2 = buildCoordTable(24, slicePermCubie, (c) => slicePermCoord(c.ep), P2_MOVES);

// ---------------------------------------------------------------------------
// Pruning tables (BFS distances, generated at startup)
// ---------------------------------------------------------------------------
function bfsTable(
  size: number,
  starts: number[],
  trans: (state: number, mi: number) => number,
  nMoves: number
): Int8Array {
  const dist = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  for (const s of starts) {
    dist[s] = 0;
    queue[tail++] = s;
  }
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    for (let mi = 0; mi < nMoves; mi++) {
      const ns = trans(cur, mi);
      if (dist[ns] < 0) {
        dist[ns] = d;
        queue[tail++] = ns;
      }
    }
  }
  return dist;
}

const pruneSliceTwist = bfsTable(
  495 * 2187,
  [SLICE_GOAL * 2187],
  (s, mi) => {
    const sl = (s / 2187) | 0;
    const tw = s - sl * 2187;
    return sliceMove[sl * 18 + mi] * 2187 + twistMove[tw * 18 + mi];
  },
  18
);
const pruneSliceFlip = bfsTable(
  495 * 2048,
  [SLICE_GOAL * 2048],
  (s, mi) => {
    const sl = (s / 2048) | 0;
    const fl = s - sl * 2048;
    return sliceMove[sl * 18 + mi] * 2048 + flipMove[fl * 18 + mi];
  },
  18
);
const pruneSliceCorner = bfsTable(
  24 * 40320,
  [0],
  (s, mi) => {
    const sp = (s / 40320) | 0;
    const cp = s - sp * 40320;
    return slicePermMoveP2[sp * 10 + mi] * 40320 + cornerMove[cp * 18 + P2_MOVES[mi]];
  },
  10
);
const pruneSliceEdge = bfsTable(
  24 * 40320,
  [0],
  (s, mi) => {
    const sp = (s / 40320) | 0;
    const ep = s - sp * 40320;
    return slicePermMoveP2[sp * 10 + mi] * 40320 + edgeMoveP2[ep * 10 + mi];
  },
  10
);

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------
const AXIS_OF = [0, 1, 2, 0, 1, 2]; // face -> axis (U/D=0, R/L=1, F/B=2)
const MAXD = 40;
const path1 = new Int32Array(MAXD);
const path2 = new Int32Array(MAXD);
const pathImp = new Int32Array(MAXD);

let budgetLeft = 0; // deterministic node budget, shared per instance
let phaseBudgetLeft = 0; // per-phase sub-budget (same node counting)
let bestLen = Infinity;
let bestMoves: number[] | null = null; // always in the ORIGINAL frame
let variantState: Cubie = identityCubie();
let currentConvert: (mv: number[]) => number[] = (mv) => mv;
let p1AttemptedDepth = -1; // phase-1 depths already completed for this variant
let p1Order = new Int32Array(ALL_MOVES);
let variantCounter = 0;
let lastVariantKey = '';
let phase2FoundDepth = 0;

// Distance of the corner-permutation coordinate (admissible for full cube).
const cornerDist = bfsTable(40320, [0], (s, mi) => cornerMove[s * 18 + mi], 18);

function phase1LB(c: Cubie): number {
  const tw = twistCoord(c.co);
  const fl = flipCoord(c.eo);
  const sl = sliceCoord(c.ep);
  return Math.max(
    pruneSliceTwist[sl * 2187 + tw],
    pruneSliceFlip[sl * 2048 + fl]
  );
}

function simplify(moves: number[]): number[] {
  const stack: number[] = [];
  for (const m of moves) {
    const face = (m / 3) | 0;
    const power = (m % 3) + 1; // quarter turns, 1..3
    const top = stack.length - 1;
    if (top >= 0 && ((stack[top] / 3) | 0) === face) {
      const sum = ((stack[top] % 3) + 1 + power) % 4;
      if (sum === 0) stack.pop();
      else stack[top] = face * 3 + (sum - 1);
    } else {
      stack.push(m);
    }
  }
  return stack;
}

function verifySolution(state: Cubie, moves: number[]): boolean {
  const c: Cubie = {
    cp: new Int8Array(state.cp),
    co: new Int8Array(state.co),
    ep: new Int8Array(state.ep),
    eo: new Int8Array(state.eo),
  };
  const tmp = identityCubie();
  for (const m of moves) {
    cubieMultiply(c, MOVE_CUBIES[m], tmp);
    c.cp.set(tmp.cp);
    c.co.set(tmp.co);
    c.ep.set(tmp.ep);
    c.eo.set(tmp.eo);
  }
  return cubieIsIdentity(c);
}

function recordSolution(variantFrameMoves: number[]): void {
  const simplified = simplify(variantFrameMoves);
  if (simplified.length < bestLen && verifySolution(variantState, simplified)) {
    bestLen = simplified.length;
    bestMoves = currentConvert(simplified);
  }
}

// --- phase 2 (coordinate IDA*) -------------------------------------------
function dfs2(cpc: number, epc: number, spc: number, limit: number, lastFace: number, depth: number): boolean {
  if (budgetLeft <= 0 || phaseBudgetLeft <= 0) return false;
  budgetLeft--;
  phaseBudgetLeft--;
  if (cpc === 0 && epc === 0 && spc === 0) {
    phase2FoundDepth = depth;
    return true;
  }
  const est = Math.max(
    pruneSliceCorner[spc * 40320 + cpc],
    pruneSliceEdge[spc * 40320 + epc]
  );
  if (est > limit || limit === 0) return false;
  for (let k = 0; k < 10; k++) {
    const m = P2_MOVES[k];
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && AXIS_OF[face] === AXIS_OF[lastFace] && face < lastFace) continue;
    path2[depth] = m;
    const ncpc = cornerMove[cpc * 18 + m];
    const nepc = edgeMoveP2[epc * 10 + k];
    const nspc = slicePermMoveP2[spc * 10 + k];
    if (dfs2(ncpc, nepc, nspc, limit - 1, face, depth + 1)) return true;
    if (budgetLeft <= 0 || phaseBudgetLeft <= 0) return false;
  }
  return false;
}

const scratchCp = new Int8Array(8);
const scratchEp = new Int8Array(12);
const tmpCp = new Int8Array(8);
const tmpEp = new Int8Array(12);

function tryPhase2(depth: number): void {
  // materialise the cubie at the end of the phase-1 path
  scratchCp.set(variantState.cp);
  scratchEp.set(variantState.ep);
  for (let d = 0; d < depth; d++) {
    const m = path1[d];
    const mb = m * 8;
    tmpCp.set(scratchCp);
    for (let i = 0; i < 8; i++) scratchCp[i] = tmpCp[M_CP[mb + i]];
    const mb12 = m * 12;
    tmpEp.set(scratchEp);
    for (let i = 0; i < 12; i++) scratchEp[i] = tmpEp[M_EP[mb12 + i]];
  }
  const cpc = permCoord8(scratchCp);
  const epc = permCoord8(scratchEp);
  const spc = slicePermCoord(scratchEp);
  const lb2 = Math.max(
    pruneSliceCorner[spc * 40320 + cpc],
    pruneSliceEdge[spc * 40320 + epc]
  );
  if (depth + lb2 >= bestLen) return;
  let cap = bestLen - depth - 1;
  if (depth > 0 && P2_SET.has(path1[depth - 1])) cap += 1; // seam merge can save 1
  for (let limit = lb2; limit <= cap; limit++) {
    if (dfs2(cpc, epc, spc, limit, -1, 0)) {
      const full: number[] = [];
      for (let i = 0; i < depth; i++) full.push(path1[i]);
      for (let i = 0; i < phase2FoundDepth; i++) full.push(path2[i]);
      recordSolution(full);
      return;
    }
    if (budgetLeft <= 0 || phaseBudgetLeft <= 0) return;
  }
}

// --- phase 1 (coordinate-only DFS over twist/flip/slice) -------------------
function dfs1(depth: number, maxD1: number, tw: number, fl: number, sl: number, lastFace: number): void {
  if (budgetLeft <= 0 || phaseBudgetLeft <= 0) return;
  budgetLeft--;
  phaseBudgetLeft--;
  if (tw === 0 && fl === 0 && sl === SLICE_GOAL) {
    if (depth > p1AttemptedDepth) {
      tryPhase2(depth);
      return;
    }
    if (depth >= maxD1) return;
    // already-attempted goal node in an earlier pass: keep searching deeper
  } else {
    const est = Math.max(
      pruneSliceTwist[sl * 2187 + tw],
      pruneSliceFlip[sl * 2048 + fl]
    );
    if (est > maxD1 - depth || depth + est >= bestLen || depth >= maxD1) return;
  }
  for (let oi = 0; oi < 18; oi++) {
    const m = p1Order[oi];
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && AXIS_OF[face] === AXIS_OF[lastFace] && face < lastFace) continue;
    path1[depth] = m;
    dfs1(
      depth + 1, maxD1,
      twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m],
      face
    );
    if (budgetLeft <= 0 || phaseBudgetLeft <= 0) return;
  }
}

function solveVariant(state: Cubie, caps: number[], convert: (mv: number[]) => number[], allotment: number): void {
  phaseBudgetLeft = Math.min(allotment, budgetLeft);
  // diversify the phase-1 move exploration order per variant call
  const shift = (variantCounter * 5) % 18;
  variantCounter++;
  p1Order = new Int32Array(18);
  for (let i = 0; i < 18; i++) p1Order[i] = ALL_MOVES[(i + shift) % 18];
  const key =
    state.cp.join(',') + '|' + state.co.join(',') + '|' +
    state.ep.join(',') + '|' + state.eo.join(',');
  if (key !== lastVariantKey) {
    lastVariantKey = key;
    p1AttemptedDepth = -1;
  }
  variantState = state;
  currentConvert = convert;
  const tw0 = twistCoord(state.co);
  const fl0 = flipCoord(state.eo);
  const sl0 = sliceCoord(state.ep);
  const lb1 = Math.max(
    pruneSliceTwist[sl0 * 2187 + tw0],
    pruneSliceFlip[sl0 * 2048 + fl0]
  );
  for (const capAbs of caps) {
    const maxD1 = Math.min(bestLen - 1, capAbs);
    if (maxD1 < lb1 || maxD1 <= p1AttemptedDepth) continue;
    dfs1(0, maxD1, tw0, fl0, sl0, -1);
    p1AttemptedDepth = Math.max(p1AttemptedDepth, maxD1);
    if (budgetLeft <= 0 || phaseBudgetLeft <= 0) break;
  }
}

// --- full-cube IDA* improvement -------------------------------------------
// Heuristic: max over the three phase-1 axis decompositions of the phase-1
// distance, and the corner-permutation distance. All admissible.
const AXIS_ROTS: Rotation[] = [
  ROTATIONS[0],
  ROTATIONS.find((r) => r.faceMap[2] === 0) as Rotation, // F axis as phase axis
  ROTATIONS.find((r) => r.faceMap[1] === 0) as Rotation, // R axis as phase axis
];
const AXIS_PI: Int32Array[] = AXIS_ROTS.map((r) => {
  const pi = new Int32Array(18);
  for (let m = 0; m < 18; m++) pi[m] = r.faceMap[(m / 3) | 0] * 3 + (m % 3);
  return pi;
});

interface AxisCoords {
  tw: number;
  fl: number;
  sl: number;
}

function axisCoordsOf(facelets: string, rot: Rotation): AxisCoords {
  // Relabel into the rotated frame (positions + letters), so the frame's
  // phase-1 coordinates are a true coordinate system of the same cube.
  const c = extractCubie(remapLetters(applyPermStr(facelets, rot.perm), rot.faceMap));
  return { tw: twistCoord(c.co), fl: flipCoord(c.eo), sl: sliceCoord(c.ep) };
}

function heuristicOf(
  tw0: number, fl0: number, sl0: number,
  tw1: number, fl1: number, sl1: number,
  tw2: number, fl2: number, sl2: number,
  cpc: number
): number {
  let h = cornerDist[cpc];
  const v0 = Math.max(pruneSliceTwist[sl0 * 2187 + tw0], pruneSliceFlip[sl0 * 2048 + fl0]);
  const v1 = Math.max(pruneSliceTwist[sl1 * 2187 + tw1], pruneSliceFlip[sl1 * 2048 + fl1]);
  const v2 = Math.max(pruneSliceTwist[sl2 * 2187 + tw2], pruneSliceFlip[sl2 * 2048 + fl2]);
  if (v0 > h) h = v0;
  if (v1 > h) h = v1;
  if (v2 > h) h = v2;
  return h;
}

function rootCoordsOf(cubie: Cubie): { a: AxisCoords[]; cpc: number; h: number } {
  const facelets = cubieToFacelets(cubie);
  const a = [
    axisCoordsOf(facelets, AXIS_ROTS[0]),
    axisCoordsOf(facelets, AXIS_ROTS[1]),
    axisCoordsOf(facelets, AXIS_ROTS[2]),
  ];
  const cpc = permCoord8(cubie.cp);
  return { a, cpc, h: heuristicOf(a[0].tw, a[0].fl, a[0].sl, a[1].tw, a[1].fl, a[1].sl, a[2].tw, a[2].fl, a[2].sl, cpc) };
}

let impBase: Cubie = identityCubie();
let impFound: number[] | null = null;

function dfsImp(
  depth: number, remaining: number, lastFace: number,
  tw0: number, fl0: number, sl0: number,
  tw1: number, fl1: number, sl1: number,
  tw2: number, fl2: number, sl2: number,
  cpc: number
): boolean {
  if (budgetLeft <= 0 || phaseBudgetLeft <= 0) return false;
  budgetLeft--;
  phaseBudgetLeft--;
  const h = heuristicOf(tw0, fl0, sl0, tw1, fl1, sl1, tw2, fl2, sl2, cpc);
  if (h > remaining) return false;
  if (h === 0) {
    const mv = Array.from(pathImp.slice(0, depth));
    if (verifySolution(impBase, mv)) {
      impFound = mv;
      return true;
    }
  }
  if (remaining === 0) return false;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && AXIS_OF[face] === AXIS_OF[lastFace] && face < lastFace) continue;
    pathImp[depth] = m;
    const p0 = AXIS_PI[0][m];
    const p1 = AXIS_PI[1][m];
    const p2 = AXIS_PI[2][m];
    if (dfsImp(
      depth + 1, remaining - 1, face,
      twistMove[tw0 * 18 + p0], flipMove[fl0 * 18 + p0], sliceMove[sl0 * 18 + p0],
      twistMove[tw1 * 18 + p1], flipMove[fl1 * 18 + p1], sliceMove[sl1 * 18 + p1],
      twistMove[tw2 * 18 + p2], flipMove[fl2 * 18 + p2], sliceMove[sl2 * 18 + p2],
      cornerMove[cpc * 18 + m]
    )) return true;
    if (budgetLeft <= 0 || phaseBudgetLeft <= 0) return false;
  }
  return false;
}

// One IDA* search for a solution of `root` with length <= maxTarget.
// Returns { moves, completed }: completed=false means the node cap ran out
// mid-search (result inconclusive).
function idaSearchRoot(
  root: Cubie, maxTarget: number, nodeCap: number
): { moves: number[] | null; completed: boolean } {
  impBase = root;
  impFound = null;
  const rc = rootCoordsOf(root);
  if (rc.h > maxTarget) return { moves: null, completed: true };
  phaseBudgetLeft = Math.min(nodeCap, budgetLeft);
  const ok = dfsImp(
    0, maxTarget, -1,
    rc.a[0].tw, rc.a[0].fl, rc.a[0].sl,
    rc.a[1].tw, rc.a[1].fl, rc.a[1].sl,
    rc.a[2].tw, rc.a[2].fl, rc.a[2].sl,
    rc.cpc
  );
  return {
    moves: ok ? impFound : null,
    completed: phaseBudgetLeft > 0 && budgetLeft > 0,
  };
}

function improveLoop(base: Cubie, facelets: string, allotment: number): void {
  if (bestMoves === null) return;
  const rootH = rootCoordsOf(base).h;
  // With a weak heuristic (rootH ~8) IDA* improvement is only worthwhile
  // when the incumbent is already within striking distance.
  if (bestLen - 1 - rootH > 6) return;
  let spent = 0;
  let target = bestLen - 1;
  while (target >= rootH && budgetLeft > 0 && spent < allotment) {
    const before = budgetLeft;
    const res = idaSearchRoot(base, target, Math.min(700000, allotment - spent));
    spent += before - budgetLeft;
    if (res.moves !== null) {
      const simplified = simplify(res.moves);
      if (simplified.length < bestLen && verifySolution(base, simplified)) {
        bestLen = simplified.length;
        bestMoves = simplified;
      }
      target = bestLen - 1;
    } else if (res.completed) {
      target--; // target provably impossible
    } else {
      break; // inconclusive: node cap exhausted
    }
  }
}

// --- orchestration ----------------------------------------------------------
function invertSequence(moves: number[]): number[] {
  const out: number[] = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    out.push(((m / 3) | 0) * 3 + (2 - (m % 3)));
  }
  return out;
}

function makeConvert(rot: Rotation, inv: boolean): (mv: number[]) => number[] {
  return (mv: number[]) => {
    const x = inv ? invertSequence(mv) : mv;
    return x.map((m) => rot.invFaceMap[(m / 3) | 0] * 3 + (m % 3));
  };
}

const IDENTITY_CONVERT = (mv: number[]): number[] => mv;

// Relabel a facelet string into a rotated frame: positions are permuted by
// the rotation AND sticker letters are renamed by the same rotation, so the
// solved string stays solved and solutions map back by inverse face rename.
function remapLetters(s: string, faceMap: Int32Array): string {
  let out = '';
  for (let i = 0; i < 54; i++) {
    out += FACE_LETTERS[faceMap[FACE_LETTERS.indexOf(s[i])]];
  }
  return out;
}

function solveInstance(facelets: string, nodeBudget: number): number[] {
  const base = extractCubie(facelets);
  if (cubieIsIdentity(base)) return [];
  budgetLeft = nodeBudget;
  bestLen = Infinity;
  bestMoves = null;
  lastVariantKey = '';
  const lb1base = phase1LB(base);

  const variantSweep = (capDelta: number, allotment: number): void => {
    outer:
    for (const rot of ROTATIONS) {
      for (const inv of [false, true]) {
        if (budgetLeft <= 0 || bestLen <= 14) break outer;
        if (rot === ROTATIONS[0] && !inv) continue;
        const rotated = remapLetters(applyPermStr(facelets, rot.perm), rot.faceMap);
        let st = extractCubie(rotated);
        if (inv) st = cubieInverse(st);
        solveVariant(st, [phase1LB(st) + capDelta], makeConvert(rot, inv), allotment);
      }
    }
  };
  variantCounter = 0;
  // Phase A: base orientation two-phase, medium phase-1 caps
  solveVariant(base, [lb1base + 4], IDENTITY_CONVERT, 4000000);
  // Phase B: full-cube IDA* improvement (only fires when gap is small)
  improveLoop(base, facelets, 800000);
  // Phase C: rotation / inverse variants, medium caps
  variantSweep(3, 600000);
  // Phase D: improvement, then deeper variant sweeps (per-variant
  // p1AttemptedDepth persists, so these continue where Phase C stopped)
  improveLoop(base, facelets, 800000);
  variantSweep(5, 700000);
  variantSweep(6, 700000);
  if (budgetLeft > 0 && bestLen > 14) {
    solveVariant(base, [lb1base + 9], IDENTITY_CONVERT, Math.min(budgetLeft, 4000000));
    improveLoop(base, facelets, budgetLeft);
  }
  if (bestMoves !== null) return bestMoves;
  return fallbackSolve(base);
}

// Last-resort plain two-phase solve with a fresh budget (should not happen).
function fallbackSolve(state: Cubie): number[] {
  budgetLeft = 50000000;
  bestLen = Infinity;
  bestMoves = null;
  lastVariantKey = '';
  solveVariant(state, [30], IDENTITY_CONVERT, 50000000);
  return bestMoves !== null ? bestMoves : [];
}

function moveToken(m: number): string {
  const face = FACE_LETTERS[(m / 3) | 0];
  const p = (m % 3) + 1;
  return p === 1 ? face : p === 2 ? face + '2' : face + "'";
}

function main(): void {
  const inputDir = existsSync('/input') ? '/input' : './input';
  const outputDir = existsSync('/output') ? '/output' : './output';
  mkdirSync(outputDir, { recursive: true });
  const ids = readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  const NODE_BUDGET_PER_INSTANCE = 34000000;
  for (const id of ids) {
    const cubeStr = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim();
    let moves: number[] = [];
    if (/^[URFDLB]{54}$/.test(cubeStr)) {
      moves = solveInstance(cubeStr, NODE_BUDGET_PER_INSTANCE);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), moves.map(moveToken).join(' '));
  }
}

main();
