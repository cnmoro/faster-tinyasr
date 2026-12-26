//! Zipformer2 (icefall, causal) encoder, stateless RNN-T decoder and joiner.
//!
//! Activations are row-major `t x channels`. One set of weights runs both ways:
//! - full context (`Model::full`): the second pass over a finished segment, no attention mask, each depthwise
//!   convolution sees the whole segment;
//! - streaming (`Stream`): 320 ms chunks with 128 frames of left context, carrying the attention keys/values, the
//!   nonlinear-attention input and the convolution tails between chunks, as icefall's `streaming_forward` does.

use crate::blob::{Blob, Buf, Reader, blob};
use crate::fbank::{BINS, Fbank};
use crate::kernels::{Linear, exp, gemm_attn_qk, gemm_attn_wv, ln, sigmoid, tanh};
use crate::pool::{copy, give, zeros};

#[cfg(feature = "bake")]
pub(crate) mod convert;

// ---------------------------------------------------------------------------------------------- pieces

/// log(1 + e^x), stable.
#[inline(always)]
fn softplus(x: f32) -> f32 {
    x.max(0.0) + ln(1.0 + exp(-x.abs()))
}

fn swoosh_l(x: &mut [f32]) {
    swoosh(x, 4.0, 0.035);
}

fn swoosh_r(x: &mut [f32]) {
    swoosh(x, 1.0, 0.313_261_7);
}

/// softplus(v - shift) - 0.08 v - c, in place.
fn swoosh(x: &mut [f32], shift: f32, c: f32) {
    #[cfg(target_arch = "aarch64")]
    let x = {
        let n = x.len() / 4 * 4;
        crate::kernels::swoosh4(&mut x[..n], shift, c);
        &mut x[n..]
    };
    crate::kernels::map(x, |v| softplus(v - shift) - 0.08 * v - c);
}

/// BiasNorm: x * exp(log_scale) / rms(x - bias), per row.
struct BiasNorm {
    bias: Buf<f32>,
    scale: f32,
}

impl BiasNorm {
    fn apply(&self, x: &mut [f32]) {
        let d = self.bias.len();
        let inv_d = 1.0 / d as f32;
        for r in x.chunks_exact_mut(d) {
            let ms = crate::kernels::sum_diff_sq(r, &self.bias) * inv_d;
            let s = self.scale / ms.sqrt();
            r.iter_mut().for_each(|v| *v *= s);
        }
    }
}

/// orig + (x - orig) * scale, per channel, into x.
fn bypass(orig: &[f32], x: &mut [f32], scale: &[f32]) {
    let d = scale.len();
    for (xr, or) in x.chunks_exact_mut(d).zip(orig.chunks_exact(d)) {
        for ((v, o), s) in xr.iter_mut().zip(or).zip(scale) {
            *v = o + (*v - o) * s;
        }
    }
}

/// x (t rows) += f(x rows, first row, rows) for blocks of rows, one task each: a module's output added to the residual
/// where it is computed (no separate pass). f may read the block's rows of x (row-wise modules) or ignore them.
fn add_rows(x: &mut [f32], t: usize, work: usize, f: impl Fn(&[f32], usize, usize) -> Vec<f32> + Sync) {
    let d = x.len() / t;
    let rb = crate::par::block_rows(t, RB);
    crate::par::chunks_mut(x, rb * d, work, |b, xo| {
        let y = f(xo, b * rb, xo.len() / d);
        add(xo, &y);
        give(y);
    });
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

/// Compact relative positional encoding (CompactRelPositionalEncoding) of relative position v.
fn rel_pe(v: f32, dim: usize, out: &mut [f32]) {
    let cl = (dim as f32).sqrt();
    let xc = cl * v.signum() * ((v.abs() + cl).ln() - cl.ln());
    let ls = dim as f32 / (2.0 * core::f32::consts::PI);
    let a = (xc / ls).atan();
    for f in 0..dim / 2 {
        let (s, c) = (a * (f + 1) as f32).sin_cos();
        out[2 * f] = c;
        out[2 * f + 1] = s;
    }
    out[dim - 1] = 1.0;
}

struct FeedForward {
    inp: Linear,
    out: Linear,
}

impl FeedForward {
    /// x += FF(x).
    fn add_to(&self, x: &mut [f32], t: usize) {
        let k = x.len() / t;
        add_rows(x, t, 2 * t * k * self.inp.n(), |xb, _, r| {
            let mut h = self.inp.apply(xb, r);
            swoosh_l(&mut h);
            let o = self.out.apply(&h, r);
            give(h);
            o
        });
    }
}

/// Rows `keep` from the end of cat(cache, new) become the new cache; returns the concatenation.
fn cat_cache(cache: Option<&mut Vec<f32>>, new: Vec<f32>) -> Vec<f32> {
    match cache {
        None => new,
        Some(c) => {
            let keep = c.len();
            let mut all = core::mem::take(c);
            all.extend_from_slice(&new);
            *c = all[all.len() - keep..].to_vec();
            all
        }
    }
}

struct AttnWeights {
    in_proj: Linear,
    pos: Linear,
    heads: usize,
    qd: usize,
    pd: usize,
}

impl AttnWeights {
    /// Attention weights heads x t x (left + t). `keys`: cached keys (left x heads*qd), updated.
    /// `masked`: key slots to ignore (len left + t).
    /// `pe`: encodings of the relative positions -(left + t - 1) ..= t - 1 (`rel_pes`, the same for every layer).
    fn apply(&self, x: &[f32], t: usize, keys: Option<&mut Vec<f32>>, left: usize, masked: &[bool], pe: &[f32]) -> Vec<f32> {
        let (h, qd, pd) = (self.heads, self.qd, self.pd);
        let y = self.in_proj.apply(x, t);
        let w = y.len() / t;
        let qdim = h * qd;
        let mut k = zeros(t * qdim);
        for i in 0..t {
            k[i * qdim..(i + 1) * qdim].copy_from_slice(&y[i * w + qdim..i * w + 2 * qdim]);
        }
        let k = cat_cache(keys, k);
        let tk = left + t;
        // projected encodings of relative positions -(left + t - 1) ..= t - 1
        let np = left + 2 * t - 1;
        let p = self.pos.apply(pe, np);
        let mut out = zeros(h * t * tk);
        // heads: one task each
        crate::par::chunks_mut(&mut out, t * tk, h * t * tk * (qd + pd), |hh, out| {
            let (mut qh, mut pt) = (zeros(t * qd), zeros(pd * np));
            // content scores: Q_h (t x qd) K_h^T, as one product
            for i in 0..t {
                qh[i * qd..(i + 1) * qd].copy_from_slice(&y[i * w + hh * qd..i * w + (hh + 1) * qd]);
            }
            let sc = gemm_attn_qk(&qh, t, &k, tk, qd, qdim, hh * qd);
            out.copy_from_slice(&sc);
            give(sc);
            // position scores: query i, key j sees relative position row n = t - 1 - i + j; with P_h transposed
            // (pd x np) each query adds pd contiguous runs
            for n in 0..np {
                for c in 0..pd {
                    pt[c * np + n] = p[n * h * pd + hh * pd + c];
                }
            }
            for i in 0..t {
                let row = &mut out[i * tk..(i + 1) * tk];
                let n0 = t - 1 - i;
                for c in 0..pd {
                    let pq = y[i * w + 2 * qdim + hh * pd + c];
                    row.iter_mut().zip(&pt[c * np + n0..c * np + n0 + tk]).for_each(|(r, v)| *r += pq * v);
                }
                for (r, &m) in row.iter_mut().zip(masked) {
                    if m {
                        *r = -1000.0;
                    }
                }
                crate::kernels::softmax_inplace(row);
            }
            [qh, pt].into_iter().for_each(give);
        });
        [y, k, p].into_iter().for_each(give);
        out
    }
}

/// y += w * x, elementwise.
#[inline(always)]
fn axpy(y: &mut [f32], w: &[f32], x: &[f32]) {
    for ((y, w), x) in y.iter_mut().zip(w).zip(x) {
        *y += w * x;
    }
}

/// Rows processed at a time by the row-wise parts of a layer (feed-forward, front end): their intermediate buffers
/// stay small (cache-resident, and under the size allocators recycle instead of mapping fresh pages each call).
const RB: usize = 64;

/// out[c] = init[c] + sum over taps of w_tap[c] * x_tap[c] (in tap order), for every channel; channels in blocks of
/// 64 (then 16) held in registers across all taps (the same sums, in the same order, as one axpy per tap; several
/// blocks of 16 so the adds are not one dependent chain).
#[inline(always)]
fn taps<'a>(out: &mut [f32], init: &[f32], taps: impl Iterator<Item = (&'a [f32], &'a [f32])> + Clone) {
    #[inline(always)]
    fn block<'a, const B: usize>(out: &mut [f32], init: &[f32], c0: usize, taps: impl Iterator<Item = (&'a [f32], &'a [f32])>) {
        let mut acc: [f32; B] = init[c0..c0 + B].try_into().unwrap();
        for (w, x) in taps {
            let (w, x): (&[f32; B], &[f32; B]) = (w[c0..c0 + B].try_into().unwrap(), x[c0..c0 + B].try_into().unwrap());
            for l in 0..B {
                acc[l] += w[l] * x[l];
            }
        }
        out[c0..c0 + B].copy_from_slice(&acc);
    }
    crate::kernels::vector(#[inline(always)] || {
        let d = out.len();
        let mut c0 = 0;
        while c0 + 64 <= d {
            block::<64>(out, init, c0, taps.clone());
            c0 += 64;
        }
        while c0 + 16 <= d {
            block::<16>(out, init, c0, taps.clone());
            c0 += 16;
        }
        if c0 < d {
            out[c0..].copy_from_slice(&init[c0..]);
            for (w, x) in taps {
                axpy(&mut out[c0..], &w[c0..], &x[c0..]);
            }
        }
    });
}


/// out (t x heads*d): per head, weights (t x tk) times values (tk x heads*d, head slice).
fn weighted(wts: &[f32], heads: usize, t: usize, tk: usize, v: &[f32], d: usize) -> Vec<f32> {
    let vd = v.len() / tk;
    let mut out = zeros(t * heads * d);
    // heads: one task each
    let per_head = crate::par::map(heads, heads * t * tk * d, |hh| {
        gemm_attn_wv(&wts[hh * t * tk..(hh + 1) * t * tk], t, tk, v, d, vd, hh * d)
    });
    for (hh, o) in per_head.iter().enumerate() {
        for i in 0..t {
            out[i * heads * d + hh * d..i * heads * d + (hh + 1) * d].copy_from_slice(&o[i * d..(i + 1) * d]);
        }
    }
    per_head.into_iter().for_each(give);
    out
}

struct SelfAttn {
    inp: Linear,
    out: Linear,
    heads: usize,
}

impl SelfAttn {
    /// x += SelfAttn(x).
    fn add_to(&self, x: &mut [f32], t: usize, wts: &[f32], tk: usize, cache: Option<&mut Vec<f32>>) {
        let v = cat_cache(cache, self.inp.apply(x, t));
        let d = self.inp.n() / self.heads;
        let o = weighted(wts, self.heads, t, tk, &v, d);
        let k = o.len() / t;
        add_rows(x, t, t * k * self.out.n(), |_, r0, r| self.out.apply(&o[r0 * k..(r0 + r) * k], r));
        give(v);
        give(o);
    }
}

struct NonlinAttn {
    inp: Linear,
    out: Linear,
    hid: usize,
}

impl NonlinAttn {
    /// x += NonlinAttn(x). Uses head 0 of the attention weights.
    fn add_to(&self, x: &mut [f32], t: usize, wts: &[f32], tk: usize, cache: Option<&mut Vec<f32>>) {
        let hid = self.hid;
        let z = self.inp.apply(x, t);
        let mut xs = zeros(t * hid);
        crate::par::chunks_mut(&mut xs, 64 * hid, t * hid * 16, |b, o| {
            crate::kernels::vector(#[inline(always)] || {
                for (i, row) in o.chunks_exact_mut(hid).enumerate() {
                    let r = &z[(b * 64 + i) * 3 * hid..(b * 64 + i + 1) * 3 * hid];
                    for c in 0..hid {
                        row[c] = r[hid + c] * tanh(r[c]);
                    }
                }
            });
        });
        let xs = cat_cache(cache, xs);
        let o = weighted(&wts[..t * tk], 1, t, tk, &xs, hid);
        add_rows(x, t, t * hid * self.out.n(), |_, r0, r| {
            let mut ob = copy(&o[r0 * hid..(r0 + r) * hid]);
            for (i, row) in ob.chunks_exact_mut(hid).enumerate() {
                let zr = &z[(r0 + i) * 3 * hid + 2 * hid..(r0 + i + 1) * 3 * hid];
                row.iter_mut().zip(zr).for_each(|(v, z)| *v *= z);
            }
            let y = self.out.apply(&ob, r);
            give(ob);
            y
        });
        [z, xs, o].into_iter().for_each(give);
    }
}

struct Conv {
    inp: Linear,
    // weights tap-major (tap x dim), so the inner loops run over contiguous channels
    causal_w: Buf<f32>, // half x dim
    causal_b: Buf<f32>,
    chunk_w: Buf<f32>, // kernel x dim
    chunk_b: Buf<f32>,
    scale: Buf<f32>, // 2 x kernel x dim
    out: Linear,
    dim: usize,
    kernel: usize,
}

impl Conv {
    /// x += Conv(x). `cache`: the last kernel/2 rows of gated input before this chunk (streaming), updated.
    fn add_to(&self, x: &mut [f32], t: usize, cache: Option<&mut Vec<f32>>) {
        let (d, k) = (self.dim, self.kernel);
        let lp = k / 2;
        // input projection and gate, row blocks: one task each
        let mut g = zeros(t * d);
        let rb = crate::par::block_rows(t, RB);
        crate::par::chunks_mut(&mut g, rb * d, 2 * t * d * d, |b, o| {
            let r = o.len() / d;
            let z = self.inp.apply(&x[b * rb * d..(b * rb + r) * d], r);
            crate::kernels::vector(#[inline(always)] || {
                for (row, z) in o.chunks_exact_mut(d).zip(z.chunks_exact(2 * d)) {
                    for c in 0..d {
                        row[c] = z[c] * sigmoid(z[d + c]);
                    }
                }
            });
            give(z);
        });
        // causal part over (left pad or cache) + this input
        let mut pad = match &cache {
            Some(c) => copy(c),
            None => zeros(lp * d),
        };
        pad.extend_from_slice(&g);
        if let Some(c) = cache {
            *c = pad[pad.len() - lp * d..].to_vec();
        }
        let half = lp + 1;
        // depthwise, output projection and the residual, row blocks: one task each
        add_rows(x, t, t * d * (half + k + d), |_, r0, rows| {
            let mut yo = zeros(rows * d);
            let mut b = vec![0.0; d];
            for i in r0..r0 + rows {
                let a = &mut yo[(i - r0) * d..(i - r0 + 1) * d];
                taps(a, &self.causal_b, (0..half).map(|u| (&self.causal_w[u * d..(u + 1) * d], &pad[(i + u) * d..(i + u + 1) * d])));
                // chunkwise part: centred kernel inside this chunk, zero outside, edge-scaled
                let (u0, u1) = (lp.saturating_sub(i), k.min(t + lp - i));
                taps(&mut b, &self.chunk_b, (u0..u1).map(|u| (&self.chunk_w[u * d..(u + 1) * d], &g[(i + u - lp) * d..(i + u - lp + 1) * d])));
                let (l, r) = if t < k { (Some(i), Some(k - t + i)) } else { ((i < k).then_some(i), (i >= t - k).then(|| i - (t - k))) };
                let row = |j: Option<usize>, half: usize| j.map(|j| &self.scale[(half * k + j) * d..(half * k + j + 1) * d]);
                let (le, re) = (row(l, 0), row(r, 1));
                match (le, re) {
                    (None, None) => {
                        for c in 0..d {
                            a[c] += b[c];
                        }
                    }
                    (Some(le), None) => {
                        for c in 0..d {
                            a[c] += b[c] * (1.0 + le[c]);
                        }
                    }
                    (None, Some(re)) => {
                        for c in 0..d {
                            a[c] += b[c] * (1.0 + re[c]);
                        }
                    }
                    (Some(le), Some(re)) => {
                        for c in 0..d {
                            a[c] += b[c] * (1.0 + le[c] + re[c]);
                        }
                    }
                }
            }
            swoosh_r(&mut yo);
            let y = self.out.apply(&yo, rows);
            give(yo);
            y
        });
        give(g);
        give(pad);
    }
}

/// Streaming state of one layer.
#[derive(Clone)]
pub struct LayerState {
    key: Vec<f32>,
    nonlin: Vec<f32>,
    val1: Vec<f32>,
    val2: Vec<f32>,
    conv1: Vec<f32>,
    conv2: Vec<f32>,
}

struct Layer {
    attn: AttnWeights,
    ff1: FeedForward,
    ff2: FeedForward,
    ff3: FeedForward,
    nonlin: NonlinAttn,
    sa1: SelfAttn,
    sa2: SelfAttn,
    conv1: Conv,
    conv2: Conv,
    norm: BiasNorm,
    bypass: Buf<f32>,
    bypass_mid: Buf<f32>,
}

impl Layer {
    #[allow(clippy::ptr_arg)]
    fn forward(&self, x: &mut Vec<f32>, t: usize, st: Option<&mut LayerState>, left: usize, masked: &[bool], pe: &[f32]) {
        let orig = copy(x);
        let tk = left + t;
        let (mut key, mut nl, mut v1, mut v2, mut c1, mut c2) = (None, None, None, None, None, None);
        if let Some(s) = st {
            key = Some(&mut s.key);
            nl = Some(&mut s.nonlin);
            v1 = Some(&mut s.val1);
            v2 = Some(&mut s.val2);
            c1 = Some(&mut s.conv1);
            c2 = Some(&mut s.conv2);
        }
        let w = self.attn.apply(x, t, key, left, masked, pe);
        self.ff1.add_to(x, t);
        self.nonlin.add_to(x, t, &w, tk, nl);
        self.sa1.add_to(x, t, &w, tk, v1);
        self.conv1.add_to(x, t, c1);
        self.ff2.add_to(x, t);
        let d = x.len() / t;
        let rb = crate::par::block_rows(t, RB);
        crate::par::chunks_mut(x, rb * d, 8 * t * d, |b, xo| bypass(&orig[b * rb * d..b * rb * d + xo.len()], xo, &self.bypass_mid));
        self.sa2.add_to(x, t, &w, tk, v2);
        self.conv2.add_to(x, t, c2);
        self.ff3.add_to(x, t);
        crate::par::chunks_mut(x, rb * d, 8 * t * d, |b, xo| {
            self.norm.apply(xo);
            bypass(&orig[b * rb * d..b * rb * d + xo.len()], xo, &self.bypass);
        });
        give(orig);
        give(w);
    }
}

struct Stack {
    layers: Vec<Layer>,
    dim: usize,
    ds: usize,
    down: Buf<f32>, // softmax of the downsample bias
    combine: Buf<f32>,
}


/// SimpleDownsample: weighted sum of `w.len()` consecutive rows (the last row repeated as padding).
fn downsample(x: &[f32], t: usize, d: usize, w: &[f32]) -> (Vec<f32>, usize) {
    let ds = w.len();
    let dt = t.div_ceil(ds);
    let mut out = zeros(dt * d);
    for i in 0..dt {
        for (k, wk) in w.iter().enumerate() {
            let s = (i * ds + k).min(t - 1);
            out[i * d..(i + 1) * d].iter_mut().zip(&x[s * d..(s + 1) * d]).for_each(|(o, v)| *o += wk * v);
        }
    }
    (out, dt)
}

impl Stack {
    /// x: t x dim. `masked`: left-context slots at 50 Hz (len left_full) that hold no audio yet.
    fn forward(&self, x: &mut Vec<f32>, t: usize, st: Option<&mut [LayerState]>, left_full: usize, masked_full: &[bool], pos_dim: usize) {
        let d = self.dim;
        let left = left_full / self.ds;
        let mut masked: Vec<bool> = (0..left).map(|j| masked_full.get(j * self.ds).copied().unwrap_or(false)).collect();
        if self.ds == 1 {
            masked.resize(left + t, false);
            run(&self.layers, x, t, st, left, &masked, pos_dim);
            return;
        }
        let orig = copy(x);
        let (mut y, dt) = downsample(x, t, d, &self.down);
        masked.resize(left + dt, false);
        run(&self.layers, &mut y, dt, st, left, &masked, pos_dim);
        let mut up = zeros(t * d);
        for i in 0..t {
            up[i * d..(i + 1) * d].copy_from_slice(&y[(i / self.ds) * d..(i / self.ds + 1) * d]);
        }
        bypass(&orig, &mut up, &self.combine);
        give(core::mem::replace(x, up));
        give(orig);
        give(y);
    }
}

fn run(layers: &[Layer], x: &mut Vec<f32>, t: usize, st: Option<&mut [LayerState]>, left: usize, masked: &[bool], pos_dim: usize) {
    // the relative-position encodings depend on (left, t) alone: once for all the layers of the stack
    let np = left + 2 * t - 1;
    let mut pe = vec![0.0; np * pos_dim];
    crate::par::chunks_mut(&mut pe, 64 * pos_dim, np * pos_dim * 16, |b, o| {
        for (i, row) in o.chunks_exact_mut(pos_dim).enumerate() {
            rel_pe((b * 64 + i) as f32 - (left + t - 1) as f32, pos_dim, row);
        }
    });
    match st {
        Some(s) => layers.iter().zip(s.iter_mut()).for_each(|(l, s)| l.forward(x, t, Some(s), left, masked, &pe)),
        None => layers.iter().for_each(|l| l.forward(x, t, None, left, masked, &pe)),
    }
}

// ---------------------------------------------------------------------------------------------- front end

/// Conv2dSubsampling + ConvNeXt, channels-last images (t x f x c).
struct Embed {
    c0: Linear, // 1 -> 8, 3x3 (im2col)
    c1: Linear, // 8 -> 32, 3x3 stride 2
    c2: Linear, // 32 -> 128, 3x3 stride (1, 2)
    dw_w: Buf<f32>, // 7 x 7 x 128 (tap-major)
    dw_b: Buf<f32>,
    pw1: Linear,
    pw2: Linear,
    out: Linear, // input order (f, c) (permuted at load from PyTorch's (c, f))
    norm: BiasNorm,
}

const FW: usize = 19; // frequency width after the convolutions
const C3: usize = 128;

/// 3x3 convolution of a channels-last image (t x f x cin), no time padding, `pf` frequency padding; the output has
/// `pad` rows of zeros before and after (what the next step wants around it, without a copy).
/// The front end's 3 convolutions have 1, 8 and 32 input channels: a constant, so the copies of each tap unroll.
#[allow(clippy::too_many_arguments)]
fn conv3(x: &[f32], t: usize, f: usize, cin: usize, lin: &Linear, st: usize, sf: usize, pf: usize, pad: usize) -> (Vec<f32>, usize, usize) {
    match cin {
        1 => conv3c::<1>(x, t, f, lin, st, sf, pf, pad),
        8 => conv3c::<8>(x, t, f, lin, st, sf, pf, pad),
        32 => conv3c::<32>(x, t, f, lin, st, sf, pf, pad),
        _ => unreachable!("front-end convolution with {cin} input channels"),
    }
}

#[allow(clippy::too_many_arguments)]
fn conv3c<const CIN: usize>(x: &[f32], t: usize, f: usize, lin: &Linear, st: usize, sf: usize, pf: usize, pad: usize) -> (Vec<f32>, usize, usize) {
    let cin = CIN;
    let to = (t - 3) / st + 1;
    let fo = (f + 2 * pf - 3) / sf + 1;
    // output time rows per block: about 256 Ki values of im2col at a time
    let tb = ((1 << 18) / (fo * 9 * cin)).max(1);
    let n = lin.n();
    let mut y = zeros((to + 2 * pad) * fo * n);
    // blocks of tb output time rows: one task each
    crate::par::chunks_mut(&mut y[pad * fo * n..(pad + to) * fo * n], tb * fo * n, to * fo * 9 * cin * n, |blk, yo| {
        let (i0, nb) = (blk * tb, yo.len() / (fo * n));
        let mut col = zeros(nb * fo * 9 * cin);
        for i in i0..i0 + nb {
            for j in 0..fo {
                let row = &mut col[((i - i0) * fo + j) * 9 * cin..((i - i0) * fo + j + 1) * 9 * cin];
                // tap-major columns (a * 3 + b) * cin + ci (`Tensors::conv_linear`): each tap is cin contiguous inputs
                for a in 0..3 {
                    for b in 0..3 {
                        let (tt, ff) = (i * st + a, (j * sf + b) as isize - pf as isize);
                        let d: &mut [f32; CIN] = (&mut row[(a * 3 + b) * cin..(a * 3 + b + 1) * cin]).try_into().unwrap();
                        *d = if ff >= 0 && (ff as usize) < f {
                            let s0 = (tt * f + ff as usize) * cin;
                            x[s0..s0 + cin].try_into().unwrap()
                        } else {
                            [0.0; CIN]
                        };
                    }
                }
            }
        }
        let mut yb = lin.apply(&col, nb * fo);
        swoosh_r(&mut yb);
        yo.copy_from_slice(&yb);
        give(col);
        give(yb);
    });
    (y, to, fo)
}

impl Embed {
    /// Convolutions up to (not including) ConvNeXt: features (t x 80) -> (t' x 19 x 128), t' = (t - 7) / 2 + 1.
    /// `pad` rows of zeros before and after the output.
    fn convs(&self, feats: &[f32], t: usize, pad: usize) -> (Vec<f32>, usize) {
        // each output goes once the next convolution has read it
        let (x0, t, f) = conv3(feats, t, 80, 1, &self.c0, 1, 1, 1, 0);
        let (x1, t, f) = conv3(&x0, t, f, 8, &self.c1, 2, 2, 0, 0);
        give(x0);
        let (x, t, _) = conv3(&x1, t, f, 32, &self.c2, 1, 2, 0, pad);
        give(x1);
        (x, t)
    }

    /// ConvNeXt over `rows` (t_in x 19 x 128) giving rows `[3, t_in - 3)` of the time-padded result: the caller
    /// supplies 3 rows of context (zeros or cache) on each side.
    fn convnext(&self, rows: &[f32], t_in: usize) -> Vec<f32> {
        let t = t_in - 6;
        let row = FW * C3;
        let tb = (RB / FW).max(1); // time rows per block (x 19 frequency rows each): one task each
        let mut z = zeros(t * row);
        let work = t * FW * (2 * C3 * self.pw1.n() + 49 * C3);
        crate::par::chunks_mut(&mut z, tb * row, work, |blk, zo| {
            let (i0, nb) = (blk * tb, zo.len() / row);
            let mut y = zeros(nb * row);
            for i in i0..i0 + nb {
                for f in 0..FW {
                    let a = &mut y[(i - i0) * row + f * C3..(i - i0) * row + (f + 1) * C3];
                    let (f0, f1) = (3usize.saturating_sub(f), 7.min(FW + 3 - f));
                    let tap = |dt: usize, df: usize| {
                        let ff = f + df - 3;
                        (&self.dw_w[(dt * 7 + df) * C3..(dt * 7 + df + 1) * C3], &rows[(i + dt) * row + ff * C3..(i + dt) * row + (ff + 1) * C3])
                    };
                    taps(a, &self.dw_b, (0..7).flat_map(|dt| (f0..f1).map(move |df| (dt, df))).map(|(dt, df)| tap(dt, df)));
                }
            }
            let mut h = self.pw1.apply(&y, nb * FW);
            swoosh_l(&mut h);
            let mut zb = self.pw2.apply(&h, nb * FW);
            add(&mut zb, &rows[(3 + i0) * row..(3 + i0 + nb) * row]);
            zo.copy_from_slice(&zb);
            [y, h, zb].into_iter().for_each(give);
        });
        z
    }

    fn finish(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = self.out.apply(x, t);
        self.norm.apply(&mut y);
        y
    }
}

blob!(BiasNorm { bias, scale });
blob!(FeedForward { inp, out });
blob!(AttnWeights { in_proj, pos, heads, qd, pd });
blob!(SelfAttn { inp, out, heads });
blob!(NonlinAttn { inp, out, hid });
blob!(Conv { inp, causal_w, causal_b, chunk_w, chunk_b, scale, out, dim, kernel });
blob!(Layer { attn, ff1, ff2, ff3, nonlin, sa1, sa2, conv1, conv2, norm, bypass, bypass_mid });
blob!(Stack { layers, dim, ds, down, combine });
blob!(Embed { c0, c1, c2, dw_w, dw_b, pw1, pw2, out, norm });

// ---------------------------------------------------------------------------------------------- model

/// A recognized token: vocabulary id, output frame (40 ms) and log-probability.
#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub id: u32,
    pub frame: u32,
    pub logp: f32,
}

struct Joiner {
    enc: Linear,
    dec: Linear,
    out: Vec<(Linear, Buf<u32>)>, // per language: output rows of the allowed ids, the ids
}
blob!(Joiner { enc, dec, out });

/// End-of-turn head: P(the speaker has finished) from the second pass's last `HEAD_K` encoder frames (attention
/// pooled + the last one) and the decoder output after the last text tokens.
pub const HEAD_K: usize = 50;
struct Head {
    e: Linear,
    pos: Buf<f32>, // HEAD_K x hidden
    att: Linear,
    d: Linear,
    out0: Linear,
    out2: Linear,
}
blob!(Head { e, pos, att, d, out0, out2 });

/// erf (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7), for the exact GELU the head was trained with.
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0 - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_7) * t - 0.284_496_74) * t + 0.254_829_6) * t * exp(-x * x);
    if x < 0.0 { -y } else { y }
}

fn gelu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = 0.5 * *v * (1.0 + erf(*v * core::f32::consts::FRAC_1_SQRT_2)));
}

impl Head {
    /// enc: HEAD_K x 512 right-aligned (the first HEAD_K - valid rows unused), dec: decoder output before the joiner.
    fn prob(&self, enc: &[f32], valid: usize, dec: &[f32]) -> f32 {
        let k = HEAD_K;
        let valid = valid.clamp(1, k);
        let d = enc.len() / k;
        let mut h = self.e.apply(&enc[(k - valid) * d..], valid);
        gelu(&mut h);
        let hd = h.len() / valid;
        for (i, row) in h.chunks_exact_mut(hd).enumerate() {
            let p = &self.pos[(k - valid + i) * hd..(k - valid + i + 1) * hd];
            row.iter_mut().zip(p).for_each(|(a, b)| *a += b);
        }
        let sc = self.att.apply(&h, valid);
        let m = sc.iter().cloned().fold(f32::MIN, f32::max);
        let wts: Vec<f32> = sc.iter().map(|v| exp(v - m)).collect();
        let z: f32 = wts.iter().sum();
        let mut x = vec![0.0; 2 * hd];
        for (i, row) in h.chunks_exact(hd).enumerate() {
            row.iter().enumerate().for_each(|(j, v)| x[j] += wts[i] / z * v);
        }
        x[hd..].copy_from_slice(&h[(valid - 1) * hd..]);
        let mut dd = self.d.apply(dec, 1);
        gelu(&mut dd);
        x.extend_from_slice(&dd);
        let mut y = self.out0.apply(&x, 1);
        gelu(&mut y);
        sigmoid(self.out2.apply(&y, 1)[0])
    }
}

/// The decoder's token embeddings (vocabulary x d): int8 rows with one scale each.
struct Emb {
    q: Buf<i8>,
    s: Buf<f32>,
    d: usize,
}
blob!(Emb { q, s, d });

impl Emb {
    /// Writes the embedding of token `id` into `out[..d]`.
    fn row_into(&self, id: u32, out: &mut [f32]) {
        let (id, d) = (id as usize, self.d);
        let sc = self.s[id];
        for (o, &c) in out[..d].iter_mut().zip(&self.q[id * d..(id + 1) * d]) {
            *o = c as f32 * sc;
        }
    }
}

/// Most tokens emitted on one encoder frame in greedy search.
const MAX_SYMBOLS: usize = 3;

/// Decoder context (last `context` tokens) and its projected output.
#[derive(Clone)]
pub struct Decoding {
    ctx: Vec<u32>,
    out: Vec<f32>,
}

/// One beam-search hypothesis: decoder state, total log-probability, tokens.
#[derive(Clone)]
struct Hyp {
    dec: Decoding,
    logp: f32,
    toks: Vec<Token>,
    pending: bool, // the last token is not yet in `dec` (advanced only if the hypothesis survives pruning)
}

pub struct Model {
    head: Head,
    embed: Embed,
    stacks: Vec<Stack>,
    out_down: Buf<f32>,
    lang_vec: Vec<Buf<f32>>,
    dec_emb: Emb,
    dec_conv: Buf<f32>, // dim x 4 x context (groups of 4 channels)
    dec_dim: usize,
    context: usize,
    joiner: Joiner,
    pos_dim: usize,
    left: usize,
    chunk: usize,
    pub pieces: Vec<String>,
    /// The languages, in the model's order.
    pub langs: Vec<String>,
    /// Speech starts above `vad_on` and ends at or below `vad_off`.
    pub vad_on: f32,
    pub vad_off: f32,
}
blob!(Model { head, embed, stacks, out_down, lang_vec, dec_emb, dec_conv, dec_dim, context, joiner, pos_dim, left, chunk, pieces, langs, vad_on, vad_off });

impl Model {
    /// The recognizer from its baked bytes.
    pub fn baked(r: &mut Reader) -> Model {
        Blob::get(r)
    }

    /// Stacks + output combination: x (t x dim0) at 50 Hz -> (ceil(t / 2) x 512) at 25 Hz.
    fn encode(&self, x: Vec<f32>, t: usize, mut states: Option<&mut [Vec<LayerState>]>, masked: &[bool]) -> (Vec<f32>, usize) {
        let mut outs: Vec<Vec<f32>> = Vec::new();
        let mut cur = x;
        let mut cd = self.stacks[0].dim;
        let left = if states.is_some() { self.left } else { 0 };
        for (s, st) in self.stacks.iter().enumerate() {
            if st.dim != cd {
                // convert_num_channels: truncate or zero-pad to this stack's width
                let mut y = zeros(t * st.dim);
                let m = st.dim.min(cd);
                for i in 0..t {
                    y[i * st.dim..i * st.dim + m].copy_from_slice(&cur[i * cd..i * cd + m]);
                }
                give(std::mem::replace(&mut cur, y));
                cd = st.dim;
            }
            let ls = states.as_deref_mut().map(|all| &mut all[s][..]);
            st.forward(&mut cur, t, ls, left, masked, self.pos_dim);
            outs.push(copy(&cur));
        }
        // full-dim output: the last stack, then the extra channels of earlier, wider stacks
        let last = self.stacks.len() - 1;
        let mut pieces = vec![(last, 0, self.stacks[last].dim)];
        let mut od = self.stacks[last].dim;
        for i in (0..last).rev() {
            let d = self.stacks[i].dim;
            if d > od {
                pieces.push((i, od, d));
                od = d;
            }
        }
        let mut full = zeros(t * od);
        for i in 0..t {
            let mut o = 0;
            for &(s, a, b) in &pieces {
                let sd = self.stacks[s].dim;
                full[i * od + o..i * od + o + b - a].copy_from_slice(&outs[s][i * sd + a..i * sd + b]);
                o += b - a;
            }
        }
        let r = downsample(&full, t, od, &self.out_down);
        give(full);
        give(cur);
        outs.into_iter().for_each(give);
        r
    }

    /// Width of the encoder output.
    fn enc_dim(&self) -> usize {
        self.stacks.iter().map(|s| s.dim).max().unwrap_or(0)
    }

    /// Full-context encoder output (frames at 25 Hz x 512) for fbank features (t x 80).
    fn encode_full(&self, feats: &[f32], t: usize, lang: usize) -> (Vec<f32>, usize) {
        // the front end's buffers (each t x 19 x 128) go as soon as they are used, before the encoder runs
        let (mut e, tc) = {
            // with ConvNeXt's 3 rows of zero context on each side
            let (rows, tc) = self.embed.convs(feats, t, 3);
            let x = self.embed.convnext(&rows, tc + 6);
            drop(rows);
            (self.embed.finish(&x, tc), tc)
        };
        let lv = &self.lang_vec[lang];
        e.chunks_exact_mut(lv.len()).for_each(|r| add(r, lv));
        self.encode(e, tc, None, &[])
    }

    /// Decoder output before the joiner's projection (dec_dim), for the last `context` tokens of `ctx`.
    fn decoder_y(&self, ctx: &[u32]) -> Vec<f32> {
        let d = self.dec_dim;
        let c = self.context;
        let mut rows = vec![0.0f32; c * d];
        for (idx, &tok) in ctx[ctx.len() - c..].iter().enumerate() {
            self.dec_emb.row_into(tok, &mut rows[idx * d..(idx + 1) * d]);
        }
        let mut y = vec![0.0; d];
        crate::kernels::dec_conv_g4(&self.dec_conv, &rows, d, c, &mut y);
        y
    }

    fn start(&self) -> Decoding {
        let ctx = vec![0; self.context];
        let out = self.joiner.dec.apply(&self.decoder_y(&ctx), 1);
        Decoding { ctx, out }
    }

    /// Emit `id`: extend the history, recompute the decoder output.
    fn advance(&self, dec: &mut Decoding, id: u32) {
        dec.ctx.push(id);
        if dec.ctx.len() > 4 * self.context {
            dec.ctx.drain(..dec.ctx.len() - self.context);
        }
        dec.out = self.joiner.dec.apply(&self.decoder_y(&dec.ctx), 1);
    }

    /// `advance` for several hypotheses at once: the joiner's decoder projection runs as one batch.
    fn advance_batch(&self, decs: &mut [&mut Decoding], ids: &[u32]) {
        let n = decs.len();
        if n == 0 {
            return;
        }
        let mut ys = Vec::with_capacity(n * self.dec_dim);
        for (dec, &id) in decs.iter_mut().zip(ids) {
            dec.ctx.push(id);
            ys.extend(self.decoder_y(&dec.ctx));
        }
        let o = self.joiner.dec.apply(&ys, n);
        let jd = o.len() / n;
        for (b, dec) in decs.iter_mut().enumerate() {
            dec.out = o[b * jd..(b + 1) * jd].to_vec();
        }
    }

    /// Joiner hidden of every hypothesis at encoder frame i (rows), from the projected encoder output `ep`.
    fn joint_rows(&self, ep: &[f32], i: usize, hyps: &[Hyp]) -> Vec<f32> {
        let jd = self.joiner.enc.n();
        let mut h = Vec::with_capacity(hyps.len() * jd);
        for hy in hyps {
            let at = h.len();
            h.resize(at + jd, 0.0);
            let (hr, e) = (&mut h[at..], &ep[i * jd..(i + 1) * jd]);
            crate::kernels::vector(#[inline(always)] || hr.iter_mut().zip(e).zip(&hy.dec.out).for_each(|((v, e), o)| *v = tanh(e + o)));
        }
        h
    }

    /// Greedy RNN-T over encoder frames, continuing from `dec`.
    fn greedy(&self, enc: &[f32], t: usize, lang: usize, dec: &mut Decoding, frame0: u32) -> Vec<Token> {
        let ep = self.joiner.enc.apply(enc, t);
        let jd = self.joiner.enc.n();
        let (out, ids) = &self.joiner.out[lang];
        let mut toks = Vec::new();
        let mut h = vec![0.0; jd];
        for i in 0..t {
            // up to MAX_SYMBOLS tokens per 40 ms frame (fast speech needs more than one)
            for _ in 0..MAX_SYMBOLS {
                let e = &ep[i * jd..(i + 1) * jd];
                crate::kernels::vector(#[inline(always)] || h.iter_mut().zip(e).zip(&dec.out).for_each(|((v, e), o)| *v = tanh(e + o)));
                let logit = out.apply(&h, 1);
                let (best, &m) = logit.iter().enumerate().fold((0, &f32::MIN), |a, b| if b.1 > a.1 { b } else { a });
                let id = ids[best];
                if id == 0 {
                    break;
                }
                let lse = crate::kernels::log_sum_exp(&logit, m);
                toks.push(Token { id, frame: frame0 + i as u32, logp: m - lse });
                self.advance(dec, id);
            }
        }
        toks
    }

    /// modified_beam_search (icefall beam_search.py): per frame, every hypothesis is extended by its log-softmax over the
    /// language's tokens; the `beam` best (hypothesis, token) pairs survive, blank keeping the text; at most one token
    /// per frame; hypotheses with the same tokens are merged (log-add).
    fn beam_search(&self, enc: &[f32], t: usize, lang: usize, beam: usize) -> Vec<Token> {
        let mut hyps = vec![Hyp { dec: self.start(), logp: 0.0, toks: Vec::new(), pending: false }];
        let ep = self.joiner.enc.apply(enc, t);
        let (out, ids) = &self.joiner.out[lang];
        let mut cand: Vec<(f32, usize, usize, f32)> = Vec::with_capacity(beam + 1); // (score, hyp, output index, token logp)
        let mut pend: Vec<u32> = Vec::with_capacity(beam);
        for i in 0..t {
            cand.clear();
            let nh = hyps.len();
            let hrows = self.joint_rows(&ep, i, &hyps);
            let lg = out.apply(&hrows, nh);
            let vn = lg.len() / nh;
            for (hi, hy) in hyps.iter().enumerate() {
                let logit = &lg[hi * vn..(hi + 1) * vn];
                let m = logit.iter().cloned().fold(f32::MIN, f32::max);
                let lse = crate::kernels::log_sum_exp(logit, m);
                for (k, &v) in logit.iter().enumerate() {
                    let score = hy.logp + v - lse;
                    if cand.len() < beam || score.total_cmp(&cand.last().unwrap().0).is_gt() {
                        let pos = cand.iter().position(|c| score.total_cmp(&c.0).is_gt()).unwrap_or(cand.len());
                        cand.insert(pos, (score, hi, k, v - lse));
                        if cand.len() > beam {
                            cand.pop();
                        }
                    }
                }
            }
            let mut next: Vec<Hyp> = Vec::with_capacity(cand.len());
            for &(score, hi, k, lp) in &cand {
                let id = ids[k];
                let mut hy = hyps[hi].clone();
                hy.logp = score;
                if id != 0 {
                    hy.toks.push(Token { id, frame: i as u32, logp: lp });
                    hy.pending = true;
                }
                if let Some(o) = next.iter_mut().find(|o| o.toks.len() == hy.toks.len() && o.toks.iter().zip(&hy.toks).all(|(a, b)| a.id == b.id)) {
                    let (a, b) = (o.logp.max(hy.logp), o.logp.min(hy.logp));
                    o.logp = a + (1.0 + exp(b - a)).ln();
                } else {
                    next.push(hy);
                }
            }
            pend.clear();
            pend.extend(next.iter().filter(|h| h.pending).map(|h| h.toks.last().unwrap().id));
            let mut decs: Vec<&mut Decoding> = next.iter_mut().filter(|h| h.pending).map(|h| { h.pending = false; &mut h.dec }).collect();
            self.advance_batch(&mut decs, &pend);
            hyps = next;
        }
        hyps.into_iter().max_by(|a, b| a.logp.total_cmp(&b.logp)).map(|h| h.toks).unwrap_or_default()
    }

    /// Second pass: full-context transcription of a finished segment (16 kHz); beam > 1: beam search of that width,
    /// else greedy. `serial_dec`: the search runs on this thread alone (its steps are small).
    pub fn full(&self, audio: &[f32], lang: usize, beam: usize, serial_dec: bool) -> Vec<Token> {
        match self.encode_audio(audio, lang) {
            Some((enc, te)) => self.search(&enc, te, lang, beam, serial_dec),
            None => Vec::new(),
        }
    }

    /// The full-context encoder output of `audio` (frames at 25 Hz x 512, their count); None if it is too short.
    pub fn encode_audio(&self, audio: &[f32], lang: usize) -> Option<(Vec<f32>, usize)> {
        let t = Fbank::num_frames(audio.len());
        if t < 16 {
            return None;
        }
        let feats = Fbank::new().frames(audio, 0, t);
        Some(self.encode_full(&feats, t, lang))
    }

    /// The decoding of an encoder output (`te` frames): beam search, or greedy for `beam` 1.
    pub fn search(&self, enc: &[f32], te: usize, lang: usize, beam: usize, serial_dec: bool) -> Vec<Token> {
        let search = || {
            if beam > 1 {
                self.beam_search(enc, te, lang, beam)
            } else {
                self.greedy(enc, te, lang, &mut self.start(), 0)
            }
        };
        if serial_dec { crate::par::serial(search) } else { search() }
    }

    /// Greedy tokens of an encoder output and P(the speaker has finished) from the end-of-turn head: the last HEAD_K
    /// encoder frames and the decoder output after the last text tokens (<eou>, id 12, skipped).
    pub fn head_on(&self, enc: &[f32], te: usize, lang: usize) -> (Vec<Token>, Option<f32>) {
        let d = self.enc_dim();
        if te == 0 || d == 0 || enc.len() < te * d {
            return (Vec::new(), None);
        }
        let enc = &enc[..te * d];
        let toks = self.greedy(enc, te, lang, &mut self.start(), 0);
        let n = te.min(HEAD_K);
        let mut last = vec![0.0; HEAD_K * d];
        last[(HEAD_K - n) * d..].copy_from_slice(&enc[(te - n) * d..te * d]);
        let mut ctx = vec![0u32; self.context];
        ctx.extend(toks.iter().map(|t| t.id).filter(|&i| i != crate::text::EOU_TOKEN));
        let p = self.head.prob(&last, n, &self.decoder_y(&ctx));
        (toks, Some(p))
    }

    pub fn stream(&self, lang: usize) -> Stream<'_> {
        Stream::new(self, lang)
    }
}

// ---------------------------------------------------------------------------------------------- streaming

/// Feature frames per chunk window and per step: 2 * chunk + 13 (7 for the convolutions, 6 for ConvNeXt), and
/// 2 * chunk.
pub struct Stream<'m> {
    m: &'m Model,
    lang: usize,
    fb: Fbank,
    audio: Vec<f32>, // samples from `audio0` on (what the next feature frames read)
    audio0: usize,
    feats: Vec<f32>, // feature frames from `feat0` on (what the next chunks read)
    feat0: usize,
    nfeat: usize, // feature frames computed so far
    chunks: usize,
    embed_cache: Vec<f32>, // 3 x 19 x 128
    states: Vec<Vec<LayerState>>,
    processed: usize, // 50 Hz frames through the encoder
    dec: Decoding,
    finished: bool,
}

impl<'m> Stream<'m> {
    fn new(m: &'m Model, lang: usize) -> Stream<'m> {
        let states = m
            .stacks
            .iter()
            .map(|st| {
                let left = m.left / st.ds;
                let d = st.dim;
                let l0 = &st.layers[0];
                let s = LayerState {
                    key: vec![0.0; left * l0.attn.heads * l0.attn.qd],
                    nonlin: vec![0.0; left * l0.nonlin.hid],
                    val1: vec![0.0; left * l0.sa1.inp.n()],
                    val2: vec![0.0; left * l0.sa2.inp.n()],
                    conv1: vec![0.0; (l0.conv1.kernel / 2) * d],
                    conv2: vec![0.0; (l0.conv2.kernel / 2) * d],
                };
                vec![s; st.layers.len()]
            })
            .collect();
        Stream {
            m,
            lang,
            fb: Fbank::new(),
            audio: Vec::new(),
            audio0: 0,
            feats: Vec::new(),
            feat0: 0,
            nfeat: 0,
            chunks: 0,
            embed_cache: vec![0.0; 3 * FW * C3],
            states,
            processed: 0,
            dec: m.start(),
            finished: false,
        }
    }

    fn window(&self) -> usize {
        2 * self.m.chunk + 13
    }

    /// Feed 16 kHz audio; returns the tokens decoded from the chunks it completed.
    pub fn accept(&mut self, x: &[f32]) -> Vec<Token> {
        self.audio.extend_from_slice(x);
        let n = self.audio0 + self.audio.len();
        let ready = if self.finished { Fbank::num_frames(n) } else { Fbank::num_ready(n) };
        if ready > self.nfeat {
            let f = self.fb.frames_at(&self.audio, self.audio0, self.nfeat, ready);
            self.feats.extend_from_slice(&f);
            self.nfeat = ready;
        }
        let mut out = Vec::new();
        let (win, step) = (self.window(), 2 * self.m.chunk);
        while self.chunks * step + win <= self.nfeat {
            let s = self.chunks * step - self.feat0;
            #[allow(clippy::unnecessary_to_owned)] // chunk borrows self mutably
            let t = self.chunk(&self.feats[s * BINS..(s + win) * BINS].to_vec());
            out.extend(t);
            self.chunks += 1;
        }
        // keep only what the next frames and chunks read: memory stays flat however long the stream runs
        let f0 = self.chunks * step;
        if f0 > self.feat0 {
            self.feats.drain(..(f0 - self.feat0) * BINS);
            self.feat0 = f0;
        }
        let a0 = (self.nfeat * 160).saturating_sub(120).max(self.audio0);
        if self.nfeat > 0 && a0 > self.audio0 {
            self.audio.drain(..a0 - self.audio0);
            self.audio0 = a0;
        }
        out
    }

    /// End of input: pad with silence so the last audio goes through (like sherpa-onnx's tail padding).
    pub fn finish(&mut self) -> Vec<Token> {
        let pad = vec![0.0; (self.window() * 160).max(16000)];
        let mut out = self.accept(&pad);
        self.finished = true;
        out.extend(self.accept(&[]));
        out
    }

    fn chunk(&mut self, feats: &[f32]) -> Vec<Token> {
        let m = self.m;
        let win = self.window();
        let (x, tc) = m.embed.convs(feats, win, 0);
        let row = FW * C3;
        let mut rows = std::mem::take(&mut self.embed_cache);
        rows.extend_from_slice(&x);
        let t = tc - 3; // = chunk
        // cache (3 rows) + 35 new rows: the 7x7 time context comes from the window itself (13 frames overlap)
        let y = m.embed.convnext(&rows, tc + 3);
        self.embed_cache = rows[t * row..(t + 3) * row].to_vec();
        let mut e = m.embed.finish(&y, t);
        let lv = &m.lang_vec[self.lang];
        e.chunks_exact_mut(lv.len()).for_each(|r| add(r, lv));
        let left = m.left;
        let masked: Vec<bool> = (0..left).map(|j| j + self.processed < left).collect();
        self.processed += t;
        let (enc, te) = m.encode(e, t, Some(&mut self.states), &masked);
        let frame0 = (self.chunks * t / 2) as u32;
        m.greedy(&enc, te, self.lang, &mut self.dec, frame0)
    }
}
