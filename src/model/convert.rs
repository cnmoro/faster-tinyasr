//! Reading TinyASR's `.tzf` files and turning them into the runtime's model (only the `bake` tool needs this).

#![allow(dead_code)]

use std::borrow::Cow;
use std::collections::BTreeMap;

use super::*;
use crate::kernels::{Packed, Quant, QuantF, Weight};

// ---------------------------------------------------------------------------------------------- weights

enum Source<'a> {
    Bytes(&'a [u8]),
}

impl<'a> Source<'a> {
    fn read_slice(&mut self, off: u64, len: usize) -> R<Cow<'a, [u8]>> {
        match self {
            Source::Bytes(b) => {
                let s = off as usize;
                let e = s.checked_add(len).ok_or(TRUNCATED)?;
                Ok(Cow::Borrowed(b.get(s..e).ok_or(TRUNCATED)?))
            }
        }
    }
}

enum TensorMeta {
    F32 {
        off: u64,
        len: usize,
    },
    Int {
        bits: u8,
        group: usize,
        row: usize,
        raw_off: u64,
        raw_len: usize,
        scale_off: u64,
        scale_len: usize,
        st: u8,
    },
}

pub struct Tensors<'a> {
    pub(crate) cfg: BTreeMap<String, i32>,
    pub(crate) text: BTreeMap<String, String>, // TZF3: text settings (language codes and rules)
    t: BTreeMap<String, (Vec<usize>, TensorMeta)>,
    src: Source<'a>,
    pub pieces: Vec<String>,
}

/// A tensor as stored: f32 values, or integer codes with one scale per `group` weights of a row (TZF2).
pub(crate) enum Data<'a> {
    F32(Vec<f32>),
    Int(Ints<'a>),
}

/// Integer codes, still as in the file (read where needed, never unpacked whole).
pub(crate) struct Ints<'a> {
    pub(crate) bits: u8,
    pub(crate) group: usize,
    pub(crate) row: usize, // padded row length (multiple of group)
    scale: Vec<f32>,
    raw: Cow<'a, [u8]>, // rows x row codes: int8, or int4 offset by 8, two per byte (low nibble first)
}

impl Ints<'_> {
    /// Code (r, c): int8, or int4 in -8..=7.
    #[inline(always)]
    pub(crate) fn code(&self, r: usize, c: usize) -> i8 {
        let i = r * self.row + c;
        if self.bits == 8 {
            self.raw[i] as i8
        } else {
            let b = self.raw[i / 2];
            (if i % 2 == 0 { b & 15 } else { b >> 4 }) as i8 - 8
        }
    }

    /// Scale of (r, c).
    #[inline(always)]
    pub(crate) fn scale(&self, r: usize, c: usize) -> f32 {
        self.scale[r * (self.row / self.group) + c / self.group]
    }

    /// Code (r, c) times its scale: the f32 weight.
    #[inline(always)]
    fn value(&self, r: usize, c: usize) -> f32 {
        self.code(r, c) as f32 * self.scale(r, c)
    }

    /// Whether every row has one scale (rows of k values, no padding): kept as int8 rows (`QuantF`, `Emb`).
    pub(crate) fn per_row(&self, k: usize) -> bool {
        self.bits == 8 && self.row == k && self.group == k
    }
}

impl Data<'_> {
    /// f32 values (rows x k, padding dropped).
    pub(crate) fn f32(self, dims: &[usize]) -> Vec<f32> {
        match self {
            Data::F32(v) => v,
            Data::Int(q) => {
                let n = dims[0];
                let k: usize = dims[1..].iter().product();
                let mut out = Vec::with_capacity(n * k);
                for r in 0..n {
                    for c in 0..k {
                        out.push(q.value(r, c));
                    }
                }
                out
            }
        }
    }
}

fn f16(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal: normalize
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (s << 31) | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub(crate) type R<T> = Result<T, &'static str>;

const TRUNCATED: &str = "model file: truncated";
const BAD: &str = "model file: corrupted tensor header";
const MISSING: &str = "model file: a tensor is missing (corrupted or wrong version?)";
pub(crate) const SHAPE: &str = "model file: a tensor has an unexpected shape (corrupted or wrong version?)";
const SETTING: &str = "model file: a setting is missing or out of range (corrupted or wrong version?)";

enum Cursor<'a> {
    Bytes(&'a [u8], usize),
}

impl<'a> Cursor<'a> {
    fn pos(&self) -> u64 {
        match self {
            Cursor::Bytes(_, p) => *p as u64,
        }
    }
    fn read_exact(&mut self, dst: &mut [u8]) -> R<()> {
        match self {
            Cursor::Bytes(b, p) => {
                let end = p.checked_add(dst.len()).ok_or(TRUNCATED)?;
                dst.copy_from_slice(b.get(*p..end).ok_or(TRUNCATED)?);
                *p = end;
                Ok(())
            }
        }
    }
    fn skip(&mut self, n: usize) -> R<u64> {
        let start = self.pos();
        match self {
            Cursor::Bytes(b, p) => {
                let end = p.checked_add(n).ok_or(TRUNCATED)?;
                if end > b.len() {
                    return Err(TRUNCATED);
                }
                *p = end;
            }
        }
        Ok(start)
    }
    fn align4(&mut self) -> R<()> {
        let pad = ((4 - (self.pos() % 4)) % 4) as usize;
        if pad != 0 {
            let _ = self.skip(pad)?;
        }
        Ok(())
    }
    fn u8(&mut self) -> R<u8> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn u16(&mut self) -> R<usize> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b) as usize)
    }
    fn u32(&mut self) -> R<usize> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b) as usize)
    }
    fn i32(&mut self) -> R<i32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }
    fn str(&mut self) -> R<String> {
        let n = self.u16()?;
        let mut buf = vec![0u8; n];
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|_| "model file: bad utf-8")
    }
    fn into_source(self) -> Source<'a> {
        match self {
            Cursor::Bytes(b, _) => Source::Bytes(b),
        }
    }
}

impl<'a> Tensors<'a> {
    /// The `.tzf` file written by `export_tzf.py` (TZF1: f32) or `export_tzf2.py` (TZF2: integer weights; TZF3: as
    /// TZF2 plus text settings after the integer ones). Every size is checked against the file, so a corrupted file is
    /// an error here, never a crash.
    #[cold]
    pub fn parse(b: &'a [u8]) -> R<Tensors<'a>> {
        Self::parse_cursor(Cursor::Bytes(b, 0))
    }
    #[cold]
    fn parse_cursor(mut r: Cursor<'a>) -> R<Tensors<'a>> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        let (v2, v3) = match &magic {
            b"TZF1" => (false, false),
            b"TZF2" => (true, false),
            // TZF4 (tinyasr 4): TZF3 + lang_dec (a version 3 library refuses it); TZF5 (tinyasr 5): may set
            // "first_block_all" = 0, which a version 4 library would ignore and decode wrongly, so it refuses TZF5;
            // TZF6 (tinyasr 6): the writing rules "lang.K.units" / "lang.K.ends" / "lang.K.trim" (Chinese: one unit per
            // character, 。？！ end a sentence), which a version 5 library would ignore (a sentence as one word);
            // TZF7 (tinyasr 7): optional VAD speech thresholds "vad_on" / "vad_off" (e.g. Arabic: ultra-soft 0.10 / 0.06),
            // which a version 6 library would ignore
            b"TZF3" | b"TZF4" | b"TZF5" | b"TZF6" | b"TZF7" => (true, true),
            _ => return Err("not a tinyasr model file (TZF1/TZF2/TZF3/TZF4/TZF5/TZF6/TZF7)"),
        };
        let mut cfg = BTreeMap::new();
        for _ in 0..r.u32()? {
            let k = r.str()?;
            let v = r.i32()?;
            cfg.insert(k, v);
        }
        let mut text = BTreeMap::new();
        if v3 {
            for _ in 0..r.u32()? {
                let k = r.str()?;
                text.insert(k, r.str()?);
            }
        }
        let mut t = BTreeMap::new();
        for _ in 0..r.u32()? {
            let k = r.str()?;
            let integer = v2 && r.u8()? == 1;
            let nd = r.u8()? as usize;
            let dims = (0..nd).map(|_| r.u32()).collect::<R<Vec<_>>>()?;
            let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or(BAD)?;
            if !integer {
                r.align4()?;
                let len = n.checked_mul(4).ok_or(BAD)?;
                let off = r.skip(len)?;
                t.insert(k, (dims, TensorMeta::F32 { off, len }));
                continue;
            }
            let (bits, group, st) = (r.u8()?, r.u32()?, r.u8()?);
            if dims.is_empty() || n == 0 || group == 0 {
                return Err(BAD);
            }
            r.align4()?;
            let rows = dims[0];
            let row = (n / rows).div_ceil(group).checked_mul(group).ok_or(BAD)?;
            let total = rows.checked_mul(row).ok_or(BAD)?;
            let raw_len = match bits {
                8 => total,
                4 => total.div_ceil(2),
                _ => return Err("model file: unsupported integer width"),
            };
            let raw_off = r.skip(raw_len)?;
            r.align4()?;
            let ns = total / group;
            let scale_len = ns.checked_mul(if st == 1 { 2 } else { 4 }).ok_or(BAD)?;
            let scale_off = r.skip(scale_len)?;
            t.insert(k, (dims, TensorMeta::Int { bits, group, row, raw_off, raw_len, scale_off, scale_len, st }));
        }
        let pieces = (0..r.u32()?).map(|_| r.str()).collect::<R<Vec<_>>>()?;
        Ok(Tensors { cfg, text, t, src: r.into_source(), pieces })
    }

    /// A setting, which must lie in lo..=hi.
    pub(crate) fn c(&self, k: &str, lo: usize, hi: usize) -> R<usize> {
        let v = *self.cfg.get(k).ok_or(SETTING)?;
        usize::try_from(v).ok().filter(|v| (lo..=hi).contains(v)).ok_or(SETTING)
    }

    fn get(&mut self, k: &str) -> R<(Vec<usize>, Vec<f32>)> {
        let (d, v) = self.take(k)?;
        let v = v.f32(&d); // integer tensors always have a row dimension (parse)
        Ok((d, v))
    }

    /// A tensor of exactly n values.
    pub(crate) fn vec(&mut self, k: &str, n: usize) -> R<Vec<f32>> {
        let v = self.get(k)?.1;
        if v.len() == n { Ok(v) } else { Err(SHAPE) }
    }

    /// A tensor of lo..=hi values.
    fn vec_in(&mut self, k: &str, lo: usize, hi: usize) -> R<Vec<f32>> {
        let v = self.get(k)?.1;
        if (lo..=hi).contains(&v.len()) { Ok(v) } else { Err(SHAPE) }
    }

    pub(crate) fn scalar(&mut self, k: &str) -> R<f32> {
        Ok(self.vec(k, 1)?[0])
    }

    /// The tensor itself (f32 or integer codes), removed and read from the backing source.
    pub(crate) fn take(&mut self, k: &str) -> R<(Vec<usize>, Data<'a>)> {
        let (dims, meta) = self.t.remove(k).ok_or(MISSING)?;
        let data = match meta {
            TensorMeta::F32 { off, len } => {
                let raw = self.src.read_slice(off, len)?;
                let v = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                Data::F32(v)
            }
            TensorMeta::Int { bits, group, row, raw_off, raw_len, scale_off, scale_len, st } => {
                let raw = self.src.read_slice(raw_off, raw_len)?;
                let sraw = self.src.read_slice(scale_off, scale_len)?;
                let scale = if st == 1 {
                    sraw.chunks_exact(2).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect()
                } else {
                    sraw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
                };
                Data::Int(Ints { bits, group, row, scale, raw })
            }
        };
        Ok((dims, data))
    }

    pub(crate) fn has(&self, k: &str) -> bool {
        self.t.contains_key(k)
    }

    /// `k`.weight (n x kk; n None: any n >= 1) and, with `bias`, `k`.bias (n). Integer weights stay integer (`Quant`)
    /// when the groups tile the row exactly; otherwise f32.
    pub(crate) fn linear(&mut self, k: &str, bias: bool, n: Option<usize>, kk: usize) -> R<Linear> {
        let b = if bias { Some(format!("{k}.bias")) } else { None };
        self.linear_named(&format!("{k}.weight"), b.as_deref(), n, kk)
    }

    /// A 3x3 convolution `k` (cout x cin x 3 x 3, with bias) as a Linear over im2col rows with tap-major columns:
    /// column (a * 3 + b) * cin + ci is PyTorch's ci * 9 + a * 3 + b. Integer weights stay integer when one group
    /// spans the row (the reordering keeps every group's set of weights); otherwise f32.
    pub(crate) fn conv_linear(&mut self, k: &str, cout: usize, cin: usize) -> R<Linear> {
        let kk = 9 * cin;
        let (d, data) = self.take(&format!("{k}.weight"))?;
        if d.first() != Some(&cout) || d[1..].iter().product::<usize>() != kk {
            return Err(SHAPE);
        }
        let b = Some(self.vec(&format!("{k}.bias"), cout)?);
        let perm = |p: usize| (p % cin) * 9 + p / cin;
        let w = match data {
            Data::Int(q) if q.row == kk && q.group == kk && kk % 16 == 0 => {
                Weight::Int(Quant::new(cout, kk, kk, q.bits == 4, |j, p| q.code(j, perm(p)), |j, _| q.scale(j, 0)))
            }
            data => {
                let v = data.f32(&d);
                let pv: Vec<f32> = (0..cout * kk).map(|i| v[(i / kk) * kk + perm(i % kk)]).collect();
                Weight::F32(Packed::from_rows(&pv, cout, kk))
            }
        };
        Ok(Linear { w, b: b.map(Into::into) })
    }

    /// As `linear`, for tensors not named X.weight / X.bias (the LSTM's weight_ih_l0 ...).
    #[cold]
    fn linear_named(&mut self, name: &str, bias: Option<&str>, n: Option<usize>, kk: usize) -> R<Linear> {
        let (d, data) = self.take(name)?;
        let rows = *d.first().ok_or(SHAPE)?;
        let cols: usize = d[1..].iter().product();
        if rows == 0 || n.is_some_and(|n| n != rows) || cols != kk || kk == 0 {
            return Err(SHAPE);
        }
        let b = match bias {
            Some(k) => Some(self.vec(k, rows)?),
            None => None,
        };
        let w = match data {
            // integer weights stay integer (int4 packed two per byte) when the groups tile the row in steps of 16
            Data::Int(q) if q.row == kk && q.group % 16 == 0 => {
                Weight::Int(Quant::new(rows, kk, q.group, q.bits == 4, |j, p| q.code(j, p), |j, c| q.scale(j, c * q.group)))
            }
            data => Weight::F32(Packed::from_rows(&data.f32(&d), rows, kk)),
        };
        Ok(Linear { w, b: b.map(Into::into) })
    }
}

// ---------------------------------------------------------------------------------------------- the model

/// The languages kept, as indices into the source model's (en, es, it, pt).
const KEEP: [(usize, &str); 2] = [(0, "en"), (3, "pt")];

impl BiasNorm {
    fn load(w: &mut Tensors, k: &str, dim: usize) -> R<BiasNorm> {
        Ok(BiasNorm { bias: w.vec(&format!("{k}.bias"), dim)?.into(), scale: exp(w.scalar(&format!("{k}.log_scale"))?) })
    }
}

impl Model {
    /// The recognizer for English and Portuguese from the `en-es-it-pt.tzf` file of TinyASR: the Spanish and Italian
    /// vocabulary blocks are dropped.
    pub fn convert(b: &[u8]) -> R<Model> {
        let mut w = Tensors::parse(b)?;
        let left = w.c("left_context", 0, 1024)?;
        let chunk = w.c("chunk", 1, 512)?;
        let context = w.c("context", 1, 16)?;
        let ns = w.c("n_stacks", 1, 16)?;
        let pos_dim = w.c("pos_dim", 2, 1024)?;
        let mut stacks: Vec<Stack> = Vec::new();
        for s in 0..ns {
            let g = |w: &Tensors, k: &str, lo, hi| w.c(&format!("{k}.{s}"), lo, hi);
            let dim = g(&w, "encoder_dim", 4, 4096)?;
            let nl = g(&w, "num_encoder_layers", 1, 64)?;
            let ds = g(&w, "downsampling_factor", 1, 64)?;
            let heads = g(&w, "num_heads", 1, 64)?;
            let qd = g(&w, "query_head_dim", 1, 1024)?;
            let pd = g(&w, "pos_head_dim", 1, 1024)?;
            let kernel = g(&w, "cnn_module_kernel", 1, 255)?;
            let half = kernel / 2 + 1;
            let hid = 3 * dim / 4;
            let base = format!("encoder.encoders.{s}{}", if ds == 1 { "" } else { ".encoder" });
            let mut layers: Vec<Layer> = Vec::new();
            for l in 0..nl {
                let p = format!("{base}.layers.{l}");
                let ff = |w: &mut Tensors, n: &str| -> R<FeedForward> {
                    let inp = w.linear(&format!("{p}.{n}.in_proj"), true, None, dim)?;
                    let out = w.linear(&format!("{p}.{n}.out_proj"), true, Some(dim), inp.n())?;
                    Ok(FeedForward { inp, out })
                };
                let conv = |w: &mut Tensors, n: &str| -> R<Conv> {
                    let q = |x: &str| format!("{p}.{n}.{x}");
                    let sc = w.vec(&q("depthwise_conv.chunkwise_conv_scale"), 2 * dim * kernel)?;
                    let (l, r) = sc.split_at(dim * kernel);
                    let mut scale = transpose(l, dim, kernel);
                    scale.extend(transpose(r, dim, kernel));
                    Ok(Conv {
                        inp: w.linear(&q("in_proj"), true, Some(2 * dim), dim)?,
                        causal_w: transpose(&w.vec(&q("depthwise_conv.causal_conv.weight"), dim * half)?, dim, half).into(),
                        causal_b: w.vec(&q("depthwise_conv.causal_conv.bias"), dim)?.into(),
                        chunk_w: transpose(&w.vec(&q("depthwise_conv.chunkwise_conv.weight"), dim * kernel)?, dim, kernel).into(),
                        chunk_b: w.vec(&q("depthwise_conv.chunkwise_conv.bias"), dim)?.into(),
                        scale: scale.into(),
                        out: w.linear(&q("out_proj"), true, Some(dim), dim)?,
                        dim,
                        kernel,
                    })
                };
                let sa = |w: &mut Tensors, n: &str| -> R<SelfAttn> {
                    let inp = w.linear(&format!("{p}.{n}.in_proj"), true, None, dim)?;
                    if inp.n() % heads != 0 {
                        return Err(SHAPE);
                    }
                    let out = w.linear(&format!("{p}.{n}.out_proj"), true, Some(dim), inp.n())?;
                    Ok(SelfAttn { inp, out, heads })
                };
                layers.push(Layer {
                    attn: AttnWeights {
                        in_proj: w.linear(&format!("{p}.self_attn_weights.in_proj"), true, Some(2 * heads * qd + heads * pd), dim)?,
                        pos: w.linear(&format!("{p}.self_attn_weights.linear_pos"), false, Some(heads * pd), pos_dim)?,
                        heads,
                        qd,
                        pd,
                    },
                    ff1: ff(&mut w, "feed_forward1")?,
                    ff2: ff(&mut w, "feed_forward2")?,
                    ff3: ff(&mut w, "feed_forward3")?,
                    nonlin: NonlinAttn {
                        inp: w.linear(&format!("{p}.nonlin_attention.in_proj"), true, Some(3 * hid), dim)?,
                        out: w.linear(&format!("{p}.nonlin_attention.out_proj"), true, Some(dim), hid)?,
                        hid,
                    },
                    sa1: sa(&mut w, "self_attn1")?,
                    sa2: sa(&mut w, "self_attn2")?,
                    conv1: conv(&mut w, "conv_module1")?,
                    conv2: conv(&mut w, "conv_module2")?,
                    norm: BiasNorm::load(&mut w, &format!("{p}.norm"), dim)?,
                    bypass: w.vec(&format!("{p}.bypass.bypass_scale"), dim)?.into(),
                    bypass_mid: w.vec(&format!("{p}.bypass_mid.bypass_scale"), dim)?.into(),
                });
            }
            let (down, combine) = if ds == 1 {
                (vec![], vec![])
            } else {
                (
                    softmax(&w.vec(&format!("encoder.encoders.{s}.downsample.bias"), ds)?),
                    w.vec(&format!("encoder.encoders.{s}.out_combiner.bypass_scale"), dim)?,
                )
            };
            stacks.push(Stack { layers, dim, ds, down: down.into(), combine: combine.into() });
        }
        let d0 = stacks[0].dim;
        let enc_dim = stacks.iter().map(|s| s.dim).max().unwrap_or(d0); // the full-dim output (`encode`)
        let out_down = softmax(&w.vec_in("encoder.downsample_output.bias", 1, 64)?);
        // front end: im2col weights stay PyTorch (cout, cin*9); `out` takes (f, c) instead of (c, f)
        let (od, odata) = w.take("encoder_embed.out.weight")?;
        let ok = FW * C3;
        if od.first() != Some(&d0) || od[1..].iter().product::<usize>() != ok {
            return Err(SHAPE);
        }
        // column f * C3 + c reads PyTorch's c * FW + f
        let perm = |p: usize| (p % C3) * FW + p / C3;
        let out_w = match odata {
            Data::Int(q) if q.per_row(ok) => Weight::I8(QuantF::new(d0, ok, |j, p| q.code(j, perm(p)), |j| q.scale(j, 0))),
            data => {
                let ow = data.f32(&od);
                let ow2: Vec<f32> = (0..d0 * ok).map(|i| ow[(i / ok) * ok + perm(i % ok)]).collect();
                Weight::F32(Packed::from_rows(&ow2, d0, ok))
            }
        };
        let pw1 = w.linear("encoder_embed.convnext.pointwise_conv1", true, None, C3)?;
        let embed = Embed {
            c0: w.conv_linear("encoder_embed.conv.0", 8, 1)?,
            c1: w.conv_linear("encoder_embed.conv.4", 32, 8)?,
            c2: w.conv_linear("encoder_embed.conv.7", C3, 32)?,
            dw_w: transpose(&w.vec("encoder_embed.convnext.depthwise_conv.weight", C3 * 49)?, C3, 49).into(),
            dw_b: w.vec("encoder_embed.convnext.depthwise_conv.bias", C3)?.into(),
            pw2: w.linear("encoder_embed.convnext.pointwise_conv2", true, Some(C3), pw1.n())?,
            pw1,
            out: Linear { w: out_w, b: Some(w.vec("encoder_embed.out.bias", d0)?.into()) },
            norm: BiasNorm::load(&mut w, "encoder_embed.out_norm", d0)?,
        };

        let n = w.c("n_langs", 1, 256)?;
        for (k, code) in KEEP {
            if w.text.get(&format!("lang.{k}")).map(String::as_str) != Some(code) {
                return Err("expected the en-es-it-pt model");
            }
        }
        let le = w.get("lang_embed.weight")?.1;
        if le.len() < n * d0 {
            return Err(SHAPE);
        }
        let lang_vec = KEEP.iter().map(|&(k, _)| le[k * d0..(k + 1) * d0].to_vec().into()).collect();

        // vocabulary: the shared block, then one block per language; keep shared + en + pt, renumbered
        let shared = w.c("shared", 0, 1 << 16)?;
        let size = w.c("lang_size", 0, 1 << 16)?;
        let old: Vec<usize> = (0..shared).chain(KEEP.iter().flat_map(|&(k, _)| shared + k * size..shared + (k + 1) * size)).collect();

        let (dd, demb) = w.take("decoder.embedding.weight")?;
        let dec_dim: usize = dd.get(1..).map_or(0, |r| r.iter().product());
        if dd.len() < 2 || dec_dim == 0 || dec_dim % 4 != 0 || dd[0] < shared + n * size {
            return Err(SHAPE);
        }
        let dec_emb = match demb {
            Data::Int(q) if q.per_row(dec_dim) => Emb {
                q: old.iter().flat_map(|&r| (0..dec_dim).map(move |c| (r, c))).map(|(r, c)| q.code(r, c)).collect::<Vec<i8>>().into(),
                s: old.iter().map(|&r| q.scale(r, 0)).collect::<Vec<f32>>().into(),
                d: dec_dim,
            },
            _ => return Err("expected int8 token embeddings"),
        };
        // ((g * context + k) * 4 + i) * 4 + (o % 4): the order of the 4x4 grouped convolution kernel
        let raw = w.vec("decoder.conv.weight", dec_dim * 4 * context)?;
        let mut dec_conv = vec![0.0f32; dec_dim / 4 * context * 16];
        for g in 0..dec_dim / 4 {
            for l in 0..4 {
                let o = g * 4 + l;
                for i in 0..4 {
                    for k in 0..context {
                        dec_conv[(g * context + k) * 16 + i * 4 + l] = raw[(o * 4 + i) * context + k];
                    }
                }
            }
        }

        let enc = w.linear("joiner.encoder_proj", true, None, enc_dim)?;
        let jdim = enc.n();
        let (_, jdata) = w.take("joiner.output_linear.weight")?;
        let Data::Int(jw) = jdata else { return Err("expected int8 joiner weights") };
        if !jw.per_row(jdim) {
            return Err(SHAPE);
        }
        let jb = w.vec("joiner.output_linear.bias", shared + n * size)?;
        // en writes the shared and English blocks; pt those plus its own (all of the kept vocabulary)
        let out = [shared + size, shared + 2 * size]
            .into_iter()
            .map(|len| {
                let ids: Vec<u32> = (0..len as u32).collect();
                let lw = Weight::I8(QuantF::new(len, jdim, |j, p| jw.code(old[j], p), |j| jw.scale(old[j], 0)));
                let b: Vec<f32> = old[..len].iter().map(|&i| jb[i]).collect();
                (Linear { w: lw, b: Some(b.into()) }, ids.into())
            })
            .collect();
        let joiner = Joiner { enc, dec: w.linear("joiner.decoder_proj", true, Some(jdim), dec_dim)?, out };

        let e = w.linear("eou_head.e.0", true, None, enc_dim)?;
        let hd = e.n();
        let d = w.linear("eou_head.d.0", true, None, dec_dim)?;
        let out0 = w.linear("eou_head.out.0", true, None, 2 * hd + d.n())?;
        let head = Head {
            pos: w.vec("eou_head.pos", HEAD_K * hd)?.into(),
            att: w.linear("eou_head.att", true, Some(1), hd)?,
            out2: w.linear("eou_head.out.2", true, None, out0.n())?,
            e,
            d,
            out0,
        };
        let prob = |k: &str, or: f32| w.text.get(k).map_or(Ok(or), |s| s.parse::<f32>().map_err(|_| SETTING));
        let (vad_on, vad_off) = (prob("vad_on", 0.5)?, prob("vad_off", 0.35)?);
        let pieces = old.iter().map(|&i| w.pieces[i].clone()).collect();
        Ok(Model {
            head,
            embed,
            stacks,
            out_down: out_down.into(),
            lang_vec,
            dec_emb,
            dec_conv: dec_conv.into(),
            dec_dim,
            context,
            joiner,
            pos_dim,
            left,
            chunk,
            pieces,
            langs: KEEP.iter().map(|&(_, c)| c.to_string()).collect(),
            vad_on,
            vad_off,
        })
    }
}

/// (rows x cols) -> (cols x rows).
fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = x[r * cols + c];
        }
    }
    t
}

fn softmax(b: &[f32]) -> Vec<f32> {
    let m = b.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = b.iter().map(|v| exp(v - m)).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}
