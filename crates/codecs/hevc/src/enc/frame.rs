//! One picture: the rate-distortion search over the coding quadtree of
//! each CTB, then the slice data written from the decisions.

use super::cabac::{Bins, Estimator, ONE_BIT, Writer};
use super::dct::{self, Quant};
use super::dist::{self, Block};
use super::inter::{Mc, Neighbours, RefPic, Search, mvd_bits};
use super::intra;
use super::pic::{Info, Maps, Motion, Planes};
use super::sao::{self, Sao};
use super::syntax::{self, Cu, Pred, SliceInfo, Tu};
use crate::cabac::{Contexts, init_contexts};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

/// Coarse luma modes tried first, then refined around the best.
const COARSE: [u8; 11] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34];

/// The samples a candidate coding unit reconstructs.
#[derive(Clone)]
struct Recon {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

impl Recon {
    fn new(n: usize) -> Self {
        Self {
            y: vec![0; n * n],
            u: vec![0; n * n / 4],
            v: vec![0; n * n / 4],
        }
    }

    fn plane_mut(&mut self, c: usize) -> &mut Vec<u8> {
        match c {
            0 => &mut self.y,
            1 => &mut self.u,
            _ => &mut self.v,
        }
    }

    fn plane(&self, c: usize) -> &[u8] {
        match c {
            0 => &self.y,
            1 => &self.u,
            _ => &self.v,
        }
    }
}

/// A decided candidate for one coding unit.
struct Leaf {
    cu: Cu,
    cost: f64,
    recon: Recon,
    est: Estimator,
}

/// The decisions of a quadtree area.
struct Choice {
    cost: f64,
    cus: Vec<Cu>,
    est: Estimator,
}

/// How far one row of CTBs has got, for the row below.
#[derive(Default)]
struct RowState {
    state: Mutex<RowProgress>,
    moved: Condvar,
}

#[derive(Default)]
struct RowProgress {
    done: usize,
    snapshot: Option<Estimator>,
    ctbs: Vec<Vec<Cu>>,
}

impl RowState {
    /// Wait until `count` CTBs of the row are done; the estimator of the
    /// row after its second CTB.
    fn wait(&self, count: usize) -> Option<Estimator> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while state.done < count {
            state = self
                .moved
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.snapshot.clone()
    }

    fn publish(&self, done: usize, snapshot: Option<Estimator>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.done = done;
        if snapshot.is_some() {
            state.snapshot = snapshot;
        }
        self.moved.notify_all();
    }

    fn finish(&self, ctbs: Vec<Vec<Cu>>) {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ctbs = ctbs;
    }

    fn into_ctbs(self) -> Vec<Vec<Cu>> {
        self.state
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .ctbs
    }
}

/// What coding one transform block gave.
struct Coded {
    levels: Vec<i32>,
    cbf: bool,
    ssd: u64,
}

pub struct Picture<'a> {
    pub src: &'a Planes,
    pub recon: Planes,
    pub maps: Maps,
    pub slice: SliceInfo,
    pub qp: i32,
    pub lambda: f64,
    pub sqrt_lambda: f64,
    pub refs: [Vec<RefPic>; 2],
    pub poc: i32,
    pub log2_ctb: u32,
    pub search_range: i32,
    mc: Mc,
    next_id: u32,
    quant: Quant,
}

impl<'a> Picture<'a> {
    pub fn new(
        src: &'a Planes,
        slice: SliceInfo,
        qp: i32,
        refs: [Vec<RefPic>; 2],
        poc: i32,
        log2_ctb: u32,
    ) -> Self {
        // λ of HM for SSD at this QP.
        let lambda = 0.57 * 2f64.powf(f64::from(qp - 12) / 3.0);
        Self {
            src,
            recon: Planes::new(src.w, src.h),
            maps: Maps::new(src.w, src.h, log2_ctb),
            slice,
            qp,
            lambda,
            sqrt_lambda: lambda.sqrt(),
            refs,
            poc,
            log2_ctb,
            search_range: 64,
            mc: Mc::default(),
            next_id: 1,
            quant: Quant {
                levels: [0; 1024],
                nonzero: 0,
            },
        }
    }

    pub fn init_type(&self) -> usize {
        if self.slice.intra_only {
            0
        } else if self.slice.b {
            2
        } else {
            1
        }
    }

    pub fn contexts(&self) -> Contexts {
        init_contexts(self.init_type(), self.qp)
    }

    /// A picture like this one, empty, to analyse rows on another thread.
    fn worker(&self) -> Picture<'a> {
        let mut p = Picture::new(
            self.src,
            self.slice,
            self.qp,
            self.refs.clone(),
            self.poc,
            self.log2_ctb,
        );
        p.search_range = self.search_range;
        p
    }

    /// Decide every CTB on up to `threads` threads: the coding units of
    /// each, in coding order. Rows run as wavefronts, each two CTBs behind
    /// the row above, and each row starts its rate estimates from the
    /// contexts the row above had after its second CTB, so the decisions
    /// do not depend on the number of threads.
    pub fn analyze(&mut self, threads: usize) -> Vec<Vec<Cu>> {
        let size = 1usize << self.log2_ctb;
        let cols = self.src.w.div_ceil(size);
        let rows = self.src.h.div_ceil(size);
        let threads = threads.clamp(1, rows);
        let rows_state: Vec<RowState> = (0..rows).map(|_| RowState::default()).collect();
        let shared = Mutex::new((
            Planes::new(self.src.w, self.src.h),
            Maps::new(self.src.w, self.src.h, self.log2_ctb),
        ));
        let next = AtomicUsize::new(0);
        let start = Estimator::new(self.contexts());
        let work = |me: &mut Picture<'a>| {
            loop {
                let row = next.fetch_add(1, Ordering::Relaxed);
                if row >= rows {
                    return;
                }
                me.analyze_row(row, (cols, size), &rows_state, &shared, &start);
            }
        };
        if threads == 1 {
            work(self);
        } else {
            std::thread::scope(|scope| {
                for _ in 1..threads {
                    let mut me = self.worker();
                    scope.spawn(move || work(&mut me));
                }
                work(self);
            });
        }
        let (recon, maps) = shared.into_inner().unwrap_or_else(PoisonError::into_inner);
        self.recon = recon;
        self.maps = maps;
        rows_state.into_iter().flat_map(|r| r.into_ctbs()).collect()
    }

    /// Decide one row of CTBs, copying in what the row above publishes
    /// as it is needed, and publishing each CTB.
    fn analyze_row(
        &mut self,
        row: usize,
        (cols, size): (usize, usize),
        rows: &[RowState],
        shared: &Mutex<(Planes, Maps)>,
        start: &Estimator,
    ) {
        let y = row * size;
        let mut copied = 0;
        let mut est = start.clone();
        let mut ctbs = Vec::with_capacity(cols);
        for col in 0..cols {
            if row > 0 {
                let above = &rows[row - 1];
                let need = (col + 2).min(cols);
                let snapshot = above.wait(need);
                if col == 0 {
                    est = snapshot.unwrap_or_else(|| start.clone());
                }
                if copied < need {
                    let guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
                    let area = (copied * size, y - size);
                    let extent = ((need - copied) * size, size);
                    self.recon.copy_area(&guard.0, area, extent);
                    self.maps.copy_area(&guard.1, area, extent);
                    copied = need;
                }
            }
            let choice = self.compress(col * size, y, self.log2_ctb, 0, &est);
            est = choice.est;
            ctbs.push(choice.cus);
            {
                let mut guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
                guard
                    .0
                    .copy_area(&self.recon, (col * size, y), (size, size));
                guard.1.copy_area(&self.maps, (col * size, y), (size, size));
            }
            let snapshot = (col == 1 || cols == 1).then(|| est.clone());
            rows[row].publish(col + 1, snapshot);
        }
        rows[row].finish(ctbs);
    }

    /// The slice data of the decided CTBs, with the SAO parameters `sao`
    /// of each when the slice turns SAO on for luma or chroma (`on`).
    pub fn write(&self, ctbs: &[Vec<Cu>], sao: &[Sao], on: (bool, bool)) -> Vec<u8> {
        let mut w = Writer::new(self.contexts());
        let size = 1usize << self.log2_ctb;
        let cols = self.src.w.div_ceil(size);
        for (i, cus) in ctbs.iter().enumerate() {
            let (x, y) = ((i % cols) * size, (i / cols) * size);
            if (on.0 || on.1)
                && let Some(p) = sao.get(i)
            {
                sao::write(&mut w, p, x > 0, y > 0, on);
            }
            let mut next = 0;
            self.write_tree(&mut w, cus, &mut next, (x, y), self.log2_ctb, 0);
            w.terminate(i + 1 == ctbs.len());
        }
        w.finish()
    }

    fn write_tree<B: Bins>(
        &self,
        b: &mut B,
        cus: &[Cu],
        next: &mut usize,
        (x, y): (usize, usize),
        log2: u32,
        depth: u32,
    ) {
        let size = 1usize << log2;
        let Some(cu) = cus.get(*next) else {
            return;
        };
        let inside = x + size <= self.src.w && y + size <= self.src.h;
        let split = cu.log2 < log2;
        if inside && log2 > self.slice.log2_min_cb {
            syntax::split_flag(b, &self.maps, (x, y), depth, split);
        }
        if split {
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                if x + dx < self.src.w && y + dy < self.src.h {
                    self.write_tree(b, cus, next, (x + dx, y + dy), log2 - 1, depth + 1);
                }
            }
        } else {
            syntax::coding_unit(b, &self.slice, &self.maps, cu, self.log2_ctb);
            *next += 1;
        }
    }

    fn compress(&mut self, x: usize, y: usize, log2: u32, depth: u32, est: &Estimator) -> Choice {
        let size = 1usize << log2;
        let inside = x + size <= self.src.w && y + size <= self.src.h;
        let can_split = log2 > self.slice.log2_min_cb;
        // Intra stops at 32×32; an intra-only picture always splits 64.
        let leaf_allowed = inside && !(log2 == 6 && self.slice.intra_only);
        let mut leaf: Option<Leaf> = None;
        if leaf_allowed {
            let mut e = est.clone();
            if can_split {
                syntax::split_flag(&mut e, &self.maps, (x, y), depth, false);
            }
            leaf = self.best_leaf(x, y, log2, depth, &e);
            if let Some(l) = &leaf {
                self.apply(&l.cu, &l.recon, depth);
            }
        }
        let early = leaf
            .as_ref()
            .is_some_and(|l| matches!(l.cu.pred, Pred::Skip { .. }));
        if can_split && !early {
            let mut e = est.clone();
            if inside {
                syntax::split_flag(&mut e, &self.maps, (x, y), depth, true);
            }
            let mut cost = self.lambda * (e.bits - est.bits) as f64 / ONE_BIT as f64;
            let mut cus = Vec::new();
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                if x + dx < self.src.w && y + dy < self.src.h {
                    let child = self.compress(x + dx, y + dy, log2 - 1, depth + 1, &e);
                    cost += child.cost;
                    e = child.est;
                    cus.extend(child.cus);
                }
                if let Some(l) = &leaf
                    && cost >= l.cost
                {
                    break;
                }
            }
            let split_wins = leaf.as_ref().is_none_or(|l| cost < l.cost);
            if split_wins {
                return Choice { cost, cus, est: e };
            }
            if let Some(l) = &leaf {
                self.apply(&l.cu, &l.recon, depth);
            }
        }
        match leaf {
            Some(l) => Choice {
                cost: l.cost,
                cus: vec![l.cu],
                est: l.est,
            },
            None => Choice {
                cost: f64::MAX,
                cus: Vec::new(),
                est: est.clone(),
            },
        }
    }

    /// Put a decided coding unit's samples and block information into the
    /// picture.
    fn apply(&mut self, cu: &Cu, recon: &Recon, depth: u32) {
        let n = 1usize << cu.log2;
        self.recon.write(0, (cu.x, cu.y), (n, n), &recon.y);
        self.recon
            .write(1, (cu.x / 2, cu.y / 2), (n / 2, n / 2), &recon.u);
        self.recon
            .write(2, (cu.x / 2, cu.y / 2), (n / 2, n / 2), &recon.v);
        let pu = self.next_id;
        self.next_id += 1;
        let (intra, mode) = match cu.pred {
            Pred::Intra { luma, .. } => (true, luma),
            _ => (false, 1),
        };
        let base = Info {
            depth: depth as u8,
            skip: matches!(cu.pred, Pred::Skip { .. }),
            intra,
            mode,
            cbf: false,
            motion: if intra { Motion::default() } else { cu.motion },
            tu: 0,
            pu,
            qp: self.qp as i8,
        };
        // A 64×64 unit has four transform units, or none when skipped.
        if cu.log2 == 6 && !cu.tus.is_empty() {
            for (i, tu) in cu.tus.iter().enumerate() {
                let (dx, dy) = ((i & 1) * 32, (i >> 1) * 32);
                let id = self.next_id;
                self.next_id += 1;
                self.maps.fill(
                    (cu.x + dx, cu.y + dy),
                    (32, 32),
                    Info {
                        cbf: tu.cbf[0],
                        tu: id,
                        ..base
                    },
                );
            }
        } else {
            let id = self.next_id;
            self.next_id += 1;
            let cbf = cu.tus.first().is_some_and(|t| t.cbf[0]);
            self.maps.fill(
                (cu.x, cu.y),
                (n, n),
                Info {
                    cbf,
                    tu: id,
                    ..base
                },
            );
        }
    }

    fn best_leaf(
        &mut self,
        x: usize,
        y: usize,
        log2: u32,
        depth: u32,
        est: &Estimator,
    ) -> Option<Leaf> {
        let mut best: Option<Leaf> = None;
        let keep = |cand: Option<Leaf>, best: &mut Option<Leaf>| {
            if let Some(c) = cand
                && best.as_ref().is_none_or(|b| c.cost < b.cost)
            {
                *best = Some(c);
            }
        };
        let mut inter_satd = f64::MAX;
        if !self.slice.intra_only {
            let (cand, satd) = self.inter_leaf(x, y, log2, depth, est);
            inter_satd = satd;
            keep(cand, &mut best);
        }
        if log2 <= 5 {
            let cand = self.intra_leaf(x, y, log2, est, inter_satd);
            keep(cand, &mut best);
        }
        best
    }

    /// Transform, quantize and reconstruct one block of plane `c` from its
    /// prediction; the reconstruction lands in `out` (rows `n` apart).
    fn code_block(
        &mut self,
        c: usize,
        (px, py): (usize, usize),
        log2: u32,
        pred: &[u8],
        intra: bool,
        out: &mut [u8],
    ) -> Coded {
        let n = 1usize << log2;
        let planes: &'a Planes = self.src;
        let stride = planes.stride(c);
        let src = planes.plane(c);
        let mut res = [0i32; 32 * 32];
        for y in 0..n {
            let s = &src[(py + y) * stride + px..][..n];
            for x in 0..n {
                res[y * n + x] = i32::from(s[x]) - i32::from(pred[y * n + x]);
            }
        }
        let qp = if c == 0 {
            self.qp
        } else {
            crate::ctu::chroma_qp(self.qp)
        };
        let round = if intra { 171 } else { 85 };
        let sad: u64 = res[..n * n]
            .iter()
            .map(|v| u64::from(v.unsigned_abs()))
            .sum();
        let cbf = if dct::surely_zero(sad, log2, qp, round) {
            false
        } else {
            let mut coeffs = [0i32; 32 * 32];
            dct::forward(&res[..n * n], log2, &mut coeffs);
            dct::quantize(&coeffs, log2, qp, round, &mut self.quant);
            self.quant.nonzero > 0
        };
        if cbf {
            dct::reconstruct(&self.quant.levels, log2, qp, &mut res);
            for i in 0..n * n {
                out[i] = (i32::from(pred[i]) + res[i]).clamp(0, 255) as u8;
            }
        } else {
            out[..n * n].copy_from_slice(&pred[..n * n]);
        }
        let ssd = dist::ssd(
            Block::new(&src[py * stride + px..], stride),
            Block::new(out, n),
            n,
            n,
        );
        Coded {
            levels: if cbf {
                self.quant.levels[..n * n].to_vec()
            } else {
                Vec::new()
            },
            cbf,
            ssd,
        }
    }

    /// Code the residual of a whole coding unit predicted by `pred`: one
    /// transform unit, or four for 64×64.
    fn code_residual(
        &mut self,
        x: usize,
        y: usize,
        log2: u32,
        pred: &Recon,
        intra: bool,
    ) -> (Vec<Tu>, Recon, u64) {
        let n = 1usize << log2;
        let mut recon = Recon::new(n);
        let mut ssd = 0;
        let tu_log2 = log2.min(5);
        let t = 1usize << tu_log2;
        let mut tus = Vec::new();
        for i in 0..(n / t) * (n / t) {
            let (dx, dy) = ((i % (n / t)) * t, (i / (n / t)) * t);
            let mut tu = Tu::default();
            for c in 0..3 {
                let (tn, ox, oy, pw) = if c == 0 {
                    (t, dx, dy, n)
                } else {
                    (t / 2, dx / 2, dy / 2, n / 2)
                };
                let (bx, by) = if c == 0 { (x, y) } else { (x / 2, y / 2) };
                let mut p = vec![0u8; tn * tn];
                let src_plane = pred.plane(c);
                for r in 0..tn {
                    p[r * tn..r * tn + tn].copy_from_slice(&src_plane[(oy + r) * pw + ox..][..tn]);
                }
                let mut out = vec![0u8; tn * tn];
                let lg = if c == 0 { tu_log2 } else { tu_log2 - 1 };
                let coded = self.code_block(c, (bx + ox, by + oy), lg, &p, intra, &mut out);
                ssd += coded.ssd;
                tu.cbf[c] = coded.cbf;
                tu.levels[c] = coded.levels;
                let dst = recon.plane_mut(c);
                for r in 0..tn {
                    dst[(oy + r) * pw + ox..][..tn].copy_from_slice(&out[r * tn..r * tn + tn]);
                }
            }
            tus.push(tu);
        }
        (tus, recon, ssd)
    }

    fn price(&self, cu: &Cu, est: &Estimator, ssd: u64) -> (f64, Estimator) {
        let mut e = est.clone();
        syntax::coding_unit(&mut e, &self.slice, &self.maps, cu, self.log2_ctb);
        let bits = (e.bits - est.bits) as f64 / ONE_BIT as f64;
        (ssd as f64 + self.lambda * bits, e)
    }

    fn intra_leaf(
        &mut self,
        x: usize,
        y: usize,
        log2: u32,
        est: &Estimator,
        inter_satd: f64,
    ) -> Option<Leaf> {
        let n = 1usize << log2;
        let refs = intra::refs(&self.recon, &self.maps, 0, (x, y), n);
        let mpm = syntax::mpm(&self.maps, (x, y), self.log2_ctb);
        let planes: &'a Planes = self.src;
        let stride = planes.w;
        let src = Block::new(&planes.y[y * stride + x..], stride);
        let sqrt_lambda = self.sqrt_lambda;
        let mut pred = vec![0u8; n * n];
        let mut scored: Vec<(f64, u8)> = Vec::with_capacity(20);
        let mut tried = [false; 35];
        let mode_bits = |m: u8| -> f64 {
            match mpm.iter().position(|&p| p == m) {
                Some(0) => 2.0,
                Some(_) => 3.0,
                None => 6.0,
            }
        };
        let mut score = |m: u8, scored: &mut Vec<(f64, u8)>, tried: &mut [bool; 35]| {
            if tried[usize::from(m)] {
                return;
            }
            tried[usize::from(m)] = true;
            intra::predict(&refs, 0, m, &mut pred);
            let satd = dist::satd(src, Block::new(&pred, n), n, n);
            scored.push((f64::from(satd) + sqrt_lambda * mode_bits(m), m));
        };
        for &m in COARSE.iter().chain(mpm.iter()) {
            score(m, &mut scored, &mut tried);
        }
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        let best_angular = scored.iter().find(|s| s.1 >= 2).map_or(26, |s| s.1);
        for d in [-2i32, 2, -1, 1] {
            let m = i32::from(best_angular) + d;
            if (2..=34).contains(&m) {
                score(m as u8, &mut scored, &mut tried);
            }
        }
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        // In an inter picture, intra is a full candidate only when its
        // prediction is near the inter one.
        if scored[0].0 > inter_satd * 1.5 {
            return None;
        }
        let keep = match log2 {
            3 => 3,
            4 => 3,
            _ => 2,
        };
        let refs_u = intra::refs(&self.recon, &self.maps, 1, (x / 2, y / 2), n / 2);
        let refs_v = intra::refs(&self.recon, &self.maps, 2, (x / 2, y / 2), n / 2);
        let mut best: Option<Leaf> = None;
        for &(_, mode) in scored.iter().take(keep) {
            let mut p = Recon::new(n);
            intra::predict(&refs, 0, mode, &mut p.y);
            intra::predict(&refs_u, 1, mode, &mut p.u);
            intra::predict(&refs_v, 2, mode, &mut p.v);
            let (tus, recon, ssd) = self.code_residual(x, y, log2, &p, true);
            let cu = Cu {
                x,
                y,
                log2,
                pred: Pred::Intra {
                    luma: mode,
                    chroma_code: 4,
                    chroma: mode,
                },
                motion: Motion::default(),
                tus,
            };
            let (cost, e) = self.price(&cu, est, ssd);
            if best.as_ref().is_none_or(|b| cost < b.cost) {
                best = Some(Leaf {
                    cu,
                    cost,
                    recon,
                    est: e,
                });
            }
        }
        best
    }

    /// Predict all three planes of a coding unit with `motion`.
    fn predict_inter(&mut self, x: usize, y: usize, n: usize, motion: &Motion) -> Recon {
        let mut p = Recon::new(n);
        self.mc
            .predict(&self.refs, motion, 0, (x, y), (n, n), &mut p.y);
        self.mc.predict(
            &self.refs,
            motion,
            1,
            (x / 2, y / 2),
            (n / 2, n / 2),
            &mut p.u,
        );
        self.mc.predict(
            &self.refs,
            motion,
            2,
            (x / 2, y / 2),
            (n / 2, n / 2),
            &mut p.v,
        );
        p
    }

    fn luma_satd(&mut self, x: usize, y: usize, n: usize, motion: &Motion, tmp: &mut [u8]) -> u32 {
        self.mc.predict(&self.refs, motion, 0, (x, y), (n, n), tmp);
        let stride = self.src.w;
        dist::satd(
            Block::new(&self.src.y[y * stride + x..], stride),
            Block::new(tmp, n),
            n,
            n,
        )
    }

    /// The best inter candidate (merge with and without a residual, or a
    /// searched vector), and the SATD cost of the best prediction.
    fn inter_leaf(
        &mut self,
        x: usize,
        y: usize,
        log2: u32,
        depth: u32,
        est: &Estimator,
    ) -> (Option<Leaf>, f64) {
        let n = 1usize << log2;
        let nb = Neighbours {
            maps: &self.maps,
            refs: &self.refs,
            poc: self.poc,
            b: self.slice.b,
            max_merge: self.slice.max_merge as usize,
            x,
            y,
            n,
        };
        let merges = nb.merge_list();
        let amvp = [
            nb.amvp(0, 0),
            if self.slice.b {
                nb.amvp(1, 0)
            } else {
                [[0; 2]; 2]
            },
        ];
        let is_b = self.slice.b;
        let mut tmp = vec![0u8; n * n];
        let mut best_satd = f64::MAX;
        // Merge candidates by SATD, the best two priced in full.
        let mut merge_scores: Vec<(f64, usize)> = Vec::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            let satd = self.luma_satd(x, y, n, m, &mut tmp);
            let cost = f64::from(satd) + self.sqrt_lambda * (1.0 + i as f64);
            merge_scores.push((cost, i));
        }
        merge_scores.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best: Option<Leaf> = None;
        let consider = |leaf: Leaf, best: &mut Option<Leaf>| {
            if best.as_ref().is_none_or(|b| leaf.cost < b.cost) {
                *best = Some(leaf);
            }
        };
        for &(satd_cost, i) in merge_scores.iter().take(2) {
            best_satd = best_satd.min(satd_cost);
            let motion = merges[i];
            let p = self.predict_inter(x, y, n, &motion);
            // Skip: the prediction is the reconstruction.
            let mut ssd = 0;
            for c in 0..3 {
                let (bx, by, bn) = if c == 0 {
                    (x, y, n)
                } else {
                    (x / 2, y / 2, n / 2)
                };
                let stride = self.src.stride(c);
                ssd += dist::ssd(
                    Block::new(&self.src.plane(c)[by * stride + bx..], stride),
                    Block::new(p.plane(c), bn),
                    bn,
                    bn,
                );
            }
            let skip = Cu {
                x,
                y,
                log2,
                pred: Pred::Skip { merge: i as u8 },
                motion,
                tus: Vec::new(),
            };
            let (cost, e) = self.price(&skip, est, ssd);
            consider(
                Leaf {
                    cu: skip,
                    cost,
                    recon: p.clone(),
                    est: e,
                },
                &mut best,
            );
            let (tus, recon, ssd) = self.code_residual(x, y, log2, &p, false);
            let cu = Cu {
                x,
                y,
                log2,
                pred: Pred::Merge { merge: i as u8 },
                motion,
                tus,
            };
            if cu.has_residual() {
                let (cost, e) = self.price(&cu, est, ssd);
                consider(
                    Leaf {
                        cu,
                        cost,
                        recon,
                        est: e,
                    },
                    &mut best,
                );
            }
        }
        // Searched motion, list by list, then both.
        let lists = if self.slice.b { 2 } else { 1 };
        let mut found: [Option<([i16; 2], usize, f64)>; 2] = [None, None];
        for list in 0..lists {
            let starts: Vec<[i16; 2]> = merges
                .iter()
                .filter(|m| m.uses(list) && m.ref_idx[list] == 0)
                .map(|m| m.mv[list])
                .chain(amvp[list])
                .collect();
            found[list] = Some(self.search((x, y, n), list, &starts, amvp[list], &mut tmp));
        }
        let ref_bits = |dir: u8| -> f64 {
            if !is_b {
                0.0
            } else if dir == 3 {
                1.0
            } else {
                2.0
            }
        };
        let mut choice: Option<(Motion, [u8; 2], f64)> = None;
        for list in 0..lists {
            if let Some((mv, mvp, cost)) = found[list] {
                let mut motion = Motion::default();
                motion.mv[list] = mv;
                motion.ref_idx[list] = 0;
                let mut mvps = [0u8; 2];
                mvps[list] = mvp as u8;
                let cost = cost + self.sqrt_lambda * ref_bits(1 << list);
                if choice.as_ref().is_none_or(|c| cost < c.2) {
                    choice = Some((motion, mvps, cost));
                }
            }
        }
        if let (Some((mv0, p0, _)), Some((mv1, p1, _))) = (found[0], found[1]) {
            let motion = Motion {
                mv: [mv0, mv1],
                ref_idx: [0, 0],
            };
            let satd = self.luma_satd(x, y, n, &motion, &mut tmp);
            let bits = |list: usize, mv: [i16; 2], p: usize| -> u32 {
                let pred = amvp[list][p];
                mvd_bits(i32::from(mv[0]) - i32::from(pred[0]))
                    + mvd_bits(i32::from(mv[1]) - i32::from(pred[1]))
                    + 1
            };
            let cost = f64::from(satd)
                + self.sqrt_lambda * (f64::from(bits(0, mv0, p0) + bits(1, mv1, p1)) + ref_bits(3));
            if choice.as_ref().is_none_or(|c| cost < c.2) {
                choice = Some((motion, [p0 as u8, p1 as u8], cost));
            }
        }
        if let Some((motion, mvp, cost)) = choice {
            best_satd = best_satd.min(cost);
            let mut mvd = [[0i32; 2]; 2];
            for list in 0..2 {
                if motion.uses(list) {
                    let pred = amvp[list][usize::from(mvp[list])];
                    mvd[list] = [
                        i32::from(motion.mv[list][0]) - i32::from(pred[0]),
                        i32::from(motion.mv[list][1]) - i32::from(pred[1]),
                    ];
                }
            }
            let p = self.predict_inter(x, y, n, &motion);
            let (tus, recon, ssd) = self.code_residual(x, y, log2, &p, false);
            let cu = Cu {
                x,
                y,
                log2,
                pred: Pred::Amvp { mvd, mvp },
                motion,
                tus,
            };
            let (cost, e) = self.price(&cu, est, ssd);
            consider(
                Leaf {
                    cu,
                    cost,
                    recon,
                    est: e,
                },
                &mut best,
            );
        }
        let _ = depth;
        (best, best_satd)
    }

    /// The vector of list `list` (reference 0) for the block, the AMVP
    /// predictor index it is coded against, and its SATD cost.
    fn search(
        &mut self,
        (x, y, n): (usize, usize, usize),
        list: usize,
        starts: &[[i16; 2]],
        amvp: [[i16; 2]; 2],
        tmp: &mut [u8],
    ) -> ([i16; 2], usize, f64) {
        let Some(reference) = self.refs[list].first().map(|r| r.planes.clone()) else {
            return ([0; 2], 0, f64::MAX);
        };
        let src: &'a Planes = self.src;
        let search = Search {
            src: &src.y,
            src_stride: self.src.w,
            x,
            y,
            n,
            reference: &reference,
            lambda: self.sqrt_lambda,
            range: self.search_range,
        };
        let (int_mv, _) = search.integer(starts, amvp[0]);
        let sqrt_lambda = self.sqrt_lambda;
        let mv_cost = |mv: [i32; 2]| -> (f64, usize) {
            let mut best = (f64::MAX, 0);
            for (i, p) in amvp.iter().enumerate() {
                let bits =
                    mvd_bits(mv[0] - i32::from(p[0])) + mvd_bits(mv[1] - i32::from(p[1])) + 1;
                let cost = sqrt_lambda * f64::from(bits);
                if cost < best.0 {
                    best = (cost, i);
                }
            }
            best
        };
        let mut motion = Motion::default();
        motion.ref_idx[list] = 0;
        let mut eval = |pic: &mut Self, mv: [i32; 2]| -> (f64, usize) {
            motion.mv[list] = [mv[0] as i16, mv[1] as i16];
            let satd = pic.luma_satd(x, y, n, &motion, tmp);
            let (c, i) = mv_cost(mv);
            (f64::from(satd) + c, i)
        };
        let mut best = int_mv;
        let (mut best_cost, mut best_mvp) = eval(self, best);
        for step in [2, 1] {
            let centre = best;
            for (ox, oy) in [
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ] {
                let mv = [centre[0] + ox * step, centre[1] + oy * step];
                let (cost, mvp) = eval(self, mv);
                if cost < best_cost {
                    best_cost = cost;
                    best_mvp = mvp;
                    best = mv;
                }
            }
        }
        ([best[0] as i16, best[1] as i16], best_mvp, best_cost)
    }
}
