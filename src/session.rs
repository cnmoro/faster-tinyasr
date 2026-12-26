//! Live recognition.
//!
//! A streaming pass (Zipformer2 transducer, 320 ms chunks) gives text while you speak. The open sentence is decoded
//! again with full context at pauses, and now and then during long speech; Silero VAD tells speech from silence and
//! the model's end-of-turn head whether the speaker has finished, which ends the sentence and makes its words final.
//! Silence costs only the VAD: after ${IDLE} frames without speech the recognizer sleeps until the next sound.

use std::sync::Arc;
use std::time::Instant;

use crate::model::{Stream, Token};
use crate::par::Exec;
use crate::text::{W, balance_quotes, cap, heard_until, is_end, norm, spans, trim_trail, words};
use crate::vad::{CHUNK, VadState};
use crate::{Models, Word};

pub(crate) const SR: i64 = 16000;
/// 40 ms frames: the unit of all cuts and of the VAD flags.
pub(crate) const FR: i64 = 640;
/// Left context of every re-decode.
const CTX: i64 = 4 * SR;
/// Frames of quiet that count as a pause (0.32 s).
const PAUSE: i64 = 8;
/// Silence the end-of-turn head is asked after (0.24 s).
pub(crate) const PAD: i64 = 6;
/// Frames of speech (0.2 s) a re-decode waits for when a sound begins.
const ONSET: usize = 5;
/// Frames of speech (0.4 s) behind words that stay when the next re-decode writes nothing.
const HEARD: usize = 10;
/// Audio a re-decode must have heard after a sentence end it writes before that sentence is frozen (s).
const SURE: f64 = 1.5;
/// Re-decoded length that forces a cut at the longest pause.
pub(crate) const CAP: i64 = 20 * SR;
/// Silence after the audio of a full pass (the model writes the last word only once it has heard some).
pub(crate) const TAIL: usize = 12800;
/// Frames without speech after which the streaming recognizer goes to sleep (2 s).
const IDLE: u32 = 50;
/// Frames fed to the recognizer when it wakes (0.64 s): the VAD marks speech a little after it starts.
const PREROLL: i64 = 16;

pub(crate) struct SessionOptions {
    /// Beam width when a sentence is closed.
    pub beam: usize,
    /// Beam width of the re-decodes while a sentence is still open.
    pub interim_beam: usize,
    /// Re-decode the open sentence at least this often during speech (samples).
    pub refine: i64,
}

/// What recognition reports, in order.
pub(crate) enum Raw {
    Commit(Vec<Word>),
    Partial { open: Vec<Word>, tail: Vec<Word> },
}

/// The encoder output the end-of-turn head read, kept for the sentence's closing decode.
struct Shared {
    at: i64,
    open0: i64,
    enc: Vec<f32>,
    te: usize,
    map: Vec<i64>,
}

pub(crate) struct Session {
    m: &'static Models,
    exec: Option<Arc<Exec>>,
    opt: SessionOptions,
    lang: usize,
    stream: Option<Stream<'static>>, // None: asleep (silence)
    stream_frame0: i64,              // frame where the current stream started
    idle: u32,
    stoks: Vec<Token>,
    pending: Vec<f32>, // input not making a whole frame yet
    aud: Vec<f32>,     // kept audio, whole frames
    vf: Vec<bool>,     // their voiced flags
    last_end: f64,     // end of the last committed word (s)
    aud0: i64,         // sample of aud[0]
    pos: i64,          // samples received (whole frames)
    open0: i64,
    open: Vec<W>,
    sure: Vec<W>, // the words of `open` that the re-decode before it wrote too
    heard: usize, // frames of speech the last re-decode that wrote words had
    full_at: i64,
    full_dirty: bool,
    quiet: i64,
    vbuf: Vec<f32>,
    vst: VadState,
    v_on: bool,
    spoke: bool,
    eou: bool,
    turn0: i64,
    gap: f64,
    ctx_len: i64,
    ended: bool,
    ntok: usize,
    dec_len: i64,
    shared: Option<Shared>,
    last_shown: String,
    finished: bool,
    ev: Vec<Raw>,
    unfinished: bool, // in a pause the end-of-turn head says the speaker goes on after
    open_ends: Vec<(f64, String)>, // sentence ends the last re-decode wrote (end s, word)
    prev_ends: Vec<(f64, String)>, // and the one before it
    last_frozen: Vec<(f64, String)>, // last few frozen words (end s, norm) to dedup late stream tail after freeze
}

impl Session {
    pub fn new(m: &'static Models, lang: usize, opt: SessionOptions, exec: Option<Arc<Exec>>) -> Session {
        Session {
            m,
            exec,
            opt,
            lang,
            stream: None,
            stream_frame0: 0,
            idle: 0,
            stoks: Vec::new(),
            pending: Vec::new(),
            aud: Vec::new(),
            vf: Vec::new(),
            last_end: 0.0,
            aud0: 0,
            pos: 0,
            open0: 0,
            open: Vec::new(),
            sure: Vec::new(),
            heard: 0,
            full_at: 0,
            full_dirty: false,
            quiet: 0,
            vbuf: Vec::new(),
            vst: VadState::new(),
            v_on: false,
            spoke: false,
            eou: false,
            turn0: 0,
            gap: 0.0,
            ctx_len: 0,
            ended: true,
            ntok: 0,
            dec_len: 0,
            shared: None,
            last_shown: String::new(),
            finished: false,
            ev: Vec::new(),
            unfinished: false,
            open_ends: Vec::new(),
            prev_ends: Vec::new(),
            last_frozen: Vec::new(),
        }
    }

    /// Feed 16 kHz audio (any length); returns what changed.
    pub fn push(&mut self, x: &[f32]) -> Vec<Raw> {
        if self.finished {
            return Vec::new();
        }
        let exec = self.exec.clone();
        crate::with_exec(exec.as_ref(), || {
            self.pending.extend_from_slice(x);
            let n = self.pending.len() / FR as usize * FR as usize;
            let frames: Vec<f32> = self.pending.drain(..n).collect();
            for f in frames.chunks_exact(FR as usize) {
                self.frame(f);
            }
        });
        std::mem::take(&mut self.ev)
    }

    /// End of audio: everything is frozen (the last `Commit`), then nothing more happens.
    pub fn finish(&mut self) -> Vec<Raw> {
        if self.finished {
            return Vec::new();
        }
        let exec = self.exec.clone();
        crate::with_exec(exec.as_ref(), || self.finish_here());
        std::mem::take(&mut self.ev)
    }

    fn finish_here(&mut self) {
        if !self.pending.is_empty() {
            let rest = std::mem::take(&mut self.pending);
            self.frame(&rest);
        }
        self.finished = true;
        if let Some(mut s) = self.stream.take() {
            let new = s.finish();
            self.take_tokens(new);
        }
        self.redecode(true);
        self.close_last();
        self.commit(true);
        self.stoks.clear();
        self.display();
    }

    /// Stream tokens, moved onto the session's timeline.
    fn take_tokens(&mut self, new: Vec<Token>) {
        let f0 = self.stream_frame0 as u32;
        self.stoks.extend(new.into_iter().map(|t| Token { frame: t.frame + f0, ..t }));
    }

    /// Words out with the given texts, timed by [`spans`] from `from` (s).
    fn out(&self, ws: &[W], texts: impl Iterator<Item = String>, from: f64) -> Vec<Word> {
        let f0 = self.aud0 / FR;
        let ws: Vec<W> = ws.iter().zip(texts).map(|(w, text)| W { w: text, ..w.clone() }).collect();
        let sp = spans(&ws, from, |f| usize::try_from(f - f0).ok().and_then(|i| self.vf.get(i).copied()));
        ws.into_iter().zip(sp).map(|(w, (start, end))| Word { text: w.w, start, end }).collect()
    }

    fn stream_words(&self) -> Vec<W> {
        words(&self.m.asr.pieces, &self.stoks, 0.0)
    }

    /// Frames [a, b) of the kept buffer, with their voiced flags. Clamped: at a sentence end the current frame's
    /// flag is not stored yet (it then counts as unvoiced).
    fn frames(&self, a: i64, b: i64) -> (&[f32], &[bool]) {
        let f0 = self.aud0 / FR;
        let (na, nv) = (self.aud.len() / FR as usize, self.vf.len());
        let (i, j) = ((a - f0) as usize, ((b - f0) as usize).min(na));
        (&self.aud[i * FR as usize..j * FR as usize], &self.vf[i.min(nv)..j.min(nv)])
    }

    /// Samples [a, b) from the kept buffer.
    fn audio(&self, a: i64, b: i64) -> &[f32] {
        let lo = (a - self.aud0).clamp(0, self.aud.len() as i64) as usize;
        let hi = (b - self.aud0).clamp(lo as i64, self.aud.len() as i64) as usize;
        &self.aud[lo..hi]
    }

    /// Keep only the audio a re-decode can still need (open region + left context).
    fn trim(&mut self) {
        let keep = (self.open0 - CTX).max(0);
        let k = ((keep - self.aud0) / FR).max(0) as usize;
        let k = k.min(self.aud.len() / FR as usize);
        self.aud.drain(..k * FR as usize);
        self.vf.drain(..k.min(self.vf.len()));
        self.aud0 += k as i64 * FR;
        // stream tokens before that too, up to a word start (the words after it come out the same)
        let first = |t: &Token| t.frame as i64 * FR >= keep;
        let word = |t: &Token| self.m.asr.pieces.get(t.id as usize).is_some_and(|p| p.starts_with('▁'));
        if let Some(j) = self.stoks.iter().position(first).and_then(|i| (1..=i).rev().find(|&j| word(&self.stoks[j]))) {
            self.stoks.drain(..j);
            self.ntok = self.ntok.saturating_sub(j);
        }
    }

    /// Capital after . ? ! (the re-decode sees the frozen sentence as left context and often continues it in
    /// lowercase).
    fn cap_first(&self, ws: &[W]) -> Vec<Word> {
        self.out(ws, ws.iter().enumerate().map(|(i, w)| if i == 0 && self.ended { cap(&w.w) } else { w.w.clone() }), self.last_end)
    }

    /// The full pass times a word a little earlier than the stream, so the stream's copy of the re-decode's last words
    /// (or a partial word piece) can pass the time filter and show twice. Takes off the front of `tw` the stream words
    /// that repeat or prefix-match the last open (or just-frozen) words within 0.8 s.
    fn drop_copies(&self, tw: &mut Vec<W>) {
        let (lw_te, last): (f64, Vec<String>) = if let Some(lw) = self.open.last() {
            (lw.te, self.open[self.open.len().saturating_sub(3)..].iter().map(|w| norm(&w.w)).collect())
        } else if let Some((te, _)) = self.last_frozen.last() {
            (*te, self.last_frozen.iter().map(|(_, w)| w.clone()).collect())
        } else {
            return;
        };
        let (mut k, mut j) = (0, 0);
        while k < tw.len() && tw[k].t < lw_te + 0.8 {
            let nt = norm(&tw[k].w);
            let Some(i) = last[j.min(last.len())..].iter().position(|w| {
                *w == nt || (!w.is_empty() && nt.chars().count() >= 2 && (w.starts_with(&nt) || nt.starts_with(w.as_str())))
            }) else {
                break;
            };
            j += i + 1;
            k += 1;
        }
        tw.drain(..k);
    }

    /// Frozen words go out once (commit); the open region and the live tail on every change.
    fn display(&mut self) {
        // stream words after the last word the re-decode wrote (not after the audio it saw: if it wrote nothing for
        // the end, the stream's words stay)
        let o0 = self.open0 as f64 / SR as f64;
        let after = self.open.last().map_or(o0, |w| w.te + 0.04);
        let mut tw: Vec<W> = self.stream_words().into_iter().filter(|w| w.t >= after && w.t >= o0).collect();
        self.drop_copies(&mut tw);
        // the tail's first letter is capitalized as one string (the first word with a letter)
        let mut open = self.cap_first(&self.open);
        let from = open.last().map_or(self.last_end, |w| w.end as f64); // the tail goes on after the open words
        let mut tail: Vec<Word> = self.out(&tw, tw.iter().map(|w| w.w.clone()), from);
        if self.open.is_empty() && self.ended {
            if let Some(w) = tail.iter_mut().find(|w| w.text.chars().any(|c| c.is_alphanumeric())) {
                w.text = cap(&w.text);
            }
        }
        // a pause the end-of-turn head says the speaker goes on after: "..." on the last word shown (no mark or a
        // plain full stop) until speech comes back; shown only, never committed
        if let Some(w) = if tail.is_empty() { open.last_mut() } else { tail.last_mut() }.filter(|w| self.unfinished && open_end(&w.text)) {
            w.text = close(&w.text, false);
        }
        let mut key = String::new();
        for w in &open {
            key.push_str(&w.text);
            key.push(' ');
        }
        key.push('\0');
        for w in &tail {
            key.push_str(&w.text);
            key.push(' ');
        }
        if key != self.last_shown {
            self.last_shown = key;
            self.ev.push(Raw::Partial { open, tail });
        }
    }

    fn redecode(&mut self, final_pass: bool) {
        // left context, by how the last sentence was cut: none after an end of utterance, 1 s after a dot inside a
        // re-decode, 4 s after a forced cut mid-sentence
        let a = self.aud0.max(self.open0 - self.ctx_len) / FR;
        let b = self.pos / FR; // frames (cuts and the buffer are frame aligned)
        if b * FR - self.open0 < SR / 5 {
            return;
        }
        let (x, map) = {
            let (fr, v) = self.frames(a, b);
            compress(fr, v, a)
        };
        self.dec_len = map.len() as i64 * FR;
        if map.is_empty() {
            return;
        }
        let t0 = Instant::now();
        // the search on this thread: other threads sleep through its small steps
        let beam = if final_pass { self.opt.beam } else { self.opt.interim_beam };
        let tk = match self.shared.take() {
            // the end-of-turn head has just encoded this very audio: decode that, don't encode twice
            Some(s) if s.open0 == self.open0 && self.ctx_len == 0 => {
                let tk = self.m.asr.search(&s.enc, s.te, self.lang, beam, true);
                return self.apply(tk, s.map, a, b, t0, Some((s.at as f64) / SR as f64));
            }
            _ => self.m.asr.full(&x, self.lang, beam, true),
        };
        self.apply(tk, map, a, b, t0, None)
    }

    /// Takes a decoding of frames [a, b) as the new open text.
    fn apply(&mut self, tk: Vec<Token>, map: Vec<i64>, a: i64, b: i64, t0: Instant, heard_to: Option<f64>) {
        // at most ~1/3 of real time on interim re-decodes: the next one waits for twice the time this one took
        self.gap = 2.0 * t0.elapsed().as_secs_f64() * SR as f64;
        // output frames are 40 ms = one input frame: back to the original timeline
        let tk: Vec<Token> = tk.iter().map(|t| Token { frame: map[(t.frame as usize).min(map.len() - 1)] as u32, ..*t }).collect();
        let all = words(&self.m.asr.pieces, &tk, 0.0);
        let prev = core::mem::take(&mut self.open);
        // the left context's own words are dropped
        let o0 = self.open0 as f64 / SR as f64 - 0.02;
        let mut open: Vec<W> = all.into_iter().filter(|w| w.t >= o0).collect();
        if let (Some(t), Some(w)) = (heard_to, open.last_mut()) {
            heard_until(w, t);
        }
        // a re-decode never takes away words that two in a row wrote: if it wrote fewer words than the last one, those
        // before its first word stay. A word only one of them wrote goes: over the first moments of a sound the model
        // often guesses words nobody said, and the next re-decode, hearing more, writes others. One that writes nothing at
        // all says nothing about them (the model goes blank on some short sentences): they stay, if they came from
        // enough speech
        let wrote = !open.is_empty();
        let near = |w: &W, l: &[W]| l.iter().any(|o| (o.te - w.te).abs() < 0.5 && norm(&o.w) == norm(&w.w));
        if open.len() < prev.len() {
            let t1 = open.first().map_or(f64::INFINITY, |w| w.t - 0.1);
            let mut keep: Vec<W> = prev.iter().filter(|w| w.te < t1 && (near(w, &self.sure) || (open.is_empty() && self.heard >= HEARD))).cloned().collect();
            keep.extend(open);
            open = keep;
        }
        if wrote {
            self.heard = self.frames(a, b).1.iter().filter(|v| **v).count();
        }
        self.sure = open.iter().filter(|w| near(w, &prev)).cloned().collect();
        let ends = open.iter().filter(|w| is_end(&w.w)).map(|w| (w.te, norm(&w.w))).collect();
        self.prev_ends = core::mem::replace(&mut self.open_ends, ends);
        self.open = open;
        self.full_at = b * FR;
        self.full_dirty = false;
        self.ntok = self.stoks.len();
        self.commit(false);
    }


    /// The first n open words are final; the open region restarts at sample `cut`, with `ctx` samples of left context.
    fn freeze(&mut self, n: usize, cut: i64, ctx: i64) {
        if n == 0 {
            return;
        }
        let mut ws = self.open[..n].to_vec();
        if self.ended {
            ws[0].w = cap(&ws[0].w);
        }
        let ws = balance_quotes(ws);
        let words = self.out(&ws, ws.iter().map(|w| w.w.clone()), self.last_end);
        if let Some(w) = words.last() {
            self.last_end = w.end as f64;
        }
        if !words.is_empty() {
            self.ev.push(Raw::Commit(words));
        }
        self.ended = is_end(&self.open[n - 1].w);
        let start = n.saturating_sub(3);
        self.last_frozen = self.open[start..n].iter().map(|w| (w.te, norm(&w.w))).collect();
        let b = (cut as f64 / FR as f64).round() as i64 * FR;
        self.open.drain(..n);
        self.open0 = b;
        self.ctx_len = ctx;
        self.trim();
    }

    fn commit(&mut self, all: bool) {
        let ws = &self.open;
        if all {
            self.freeze(ws.len(), self.pos, 0);
            return;
        }
        let at = |j: usize| ((ws[j].te + ws[j + 1].t) / 2.0 * SR as f64).round() as i64;
        // a sentence end that the next sentence has already followed, once the re-decode heard SURE of audio after it
        // and the one before wrote it there too (one over a short stretch can end a sentence at a pause that more
        // audio shows to go on; the open text is on screen either way)
        if let Some(j) = (0..ws.len().saturating_sub(1)).rev().find(|&j| is_end(&ws[j].w)) {
            let heard = (self.full_at as f64 / SR as f64 - ws[j].te) >= SURE;
            if !heard || !self.prev_ends.iter().any(|(te, w)| (te - ws[j].te).abs() < 0.12 && *w == norm(&ws[j].w)) {
                return;
            }
            let cut = at(j);
            self.freeze(j + 1, cut, SR);
            return;
        }
        // no dot: when the re-decoded audio passes CAP, cut at the longest pause between words
        if self.dec_len > CAP && ws.len() > 1 {
            if let Some(j) = longest_pause(ws) {
                let cut = at(j);
                self.freeze(j + 1, cut, CTX);
            }
        }
    }


    /// The sentence is over (end of utterance): freeze the open text, words the re-decode did not give taken from the
    /// stream; a dot is added if the model wrote none.
    fn end_sentence(&mut self) {
        let p0 = self.pos - self.quiet * FR; // where the pause began
        if self.full_dirty || self.full_at < self.pos - FR || self.opt.beam != self.opt.interim_beam {
            self.redecode(true);
        }
        self.shared = None;
        let o0 = self.open0 as f64 / SR as f64;
        let after = self.open.last().map_or(o0, |w| w.te + 0.04);
        let lim = p0 as f64 / SR as f64 + 0.5;
        let mut extra: Vec<W> = self.stream_words().into_iter().filter(|w| w.t >= after && w.t >= o0 && w.t < lim).collect();
        self.drop_copies(&mut extra);
        self.open.extend(extra);
        self.spoke = false;
        self.unfinished = false;
        self.turn0 = self.pos;
        let Some(last) = self.open.last_mut() else {
            // nothing said (a noise the VAD took for speech): done with this audio, as in file mode; left in the open
            // region, it would be decoded again with the next sentence, and the model writes words on it
            self.open0 = self.pos - FR;
            self.ctx_len = 0;
            self.trim();
            return;
        };
        if !is_end(&last.w) {
            last.w = [trim_trail(&last.w), "."].concat();
        }
        self.freeze(self.open.len(), self.pos - FR, 0);
    }

    /// End of audio with the last sentence open: if it ends with no mark or a plain full stop, the end-of-turn head
    /// decides: the speaker had finished, a full stop (kept, or added); they were cut off mid-thought, "...".
    fn close_last(&mut self) {
        if self.open.last().is_none_or(|w| !open_end(&w.w)) {
            return;
        }
        let from = self.aud0.max(self.turn0).max(self.pos - 30 * SR);
        let mut turn = self.audio(from, self.pos).to_vec();
        turn.resize(turn.len() + (PAD - self.quiet.min(PAD)) as usize * FR as usize, 0.0);
        let Some(p) = self.m.eou(&turn, self.lang) else { return };
        if let Some(last) = self.open.last_mut() {
            last.w = close(&last.w, p > 0.5);
        }
    }

    /// P(the speaker has finished) at this point of a pause.
    fn ask_head(&mut self) -> Option<f32> {
        if self.ctx_len == 0 {
            // the turn as the closing decode hears it (long silences cut): its encoding is then decoded, not redone
            let (mut x, map) = {
                let (fr, v) = self.frames(self.open0 / FR, self.pos / FR);
                compress(fr, v, self.open0 / FR)
            };
            x.truncate(map.len() * FR as usize);
            let (enc, te) = self.m.asr.encode_audio(&x, self.lang)?;
            let p = self.m.asr.head_on(&enc, te, self.lang).1?;
            if p > 0.5 {
                self.shared = Some(Shared { at: self.pos, open0: self.open0, enc, te, map });
            }
            Some(p)
        } else {
            let from = self.aud0.max(self.turn0).max(self.pos - 30 * SR);
            self.m.eou(self.audio(from, self.pos), self.lang)
        }
    }

    /// The streaming pass over one frame; it sleeps through silence.
    fn stream_frame(&mut self, fr: &[f32], voiced: bool) {
        if voiced {
            self.idle = 0;
        } else {
            self.idle = self.idle.saturating_add(1);
        }
        if self.stream.is_none() {
            if !voiced {
                // nothing to hear: keep only the pre-roll
                if !self.spoke && self.open.is_empty() && self.idle > IDLE {
                    // keep the last second: what a re-decode wants before speech (`compress`)
                    self.open0 = self.open0.max(self.pos - 25 * FR);
                    self.ctx_len = 0;
                    self.trim();
                }
                return;
            }
            // wake: a fresh recognizer, given the audio just before the VAD noticed
            let from = (self.pos - PREROLL * FR).max(self.aud0).max(self.open0.min(self.pos - FR));
            self.stream = Some(self.m.asr.stream(self.lang));
            self.stream_frame0 = from / FR;
            let pre = self.audio(from, self.pos).to_vec();
            let new = self.stream.as_mut().map(|s| s.accept(&pre)).unwrap_or_default();
            self.take_tokens(new);
            return;
        }
        let new = self.stream.as_mut().map(|s| s.accept(fr)).unwrap_or_default();
        self.take_tokens(new);
        if self.idle > IDLE && !self.spoke && self.open.is_empty() && self.stoks.len() <= self.ntok {
            self.stream = None;
            self.stoks.clear();
            self.ntok = 0;
        }
    }

    /// One 40 ms frame (the last one of the audio may be shorter; it is zero padded).
    fn frame(&mut self, fr: &[f32]) {
        let mut f = vec![0.0; FR as usize];
        f[..fr.len()].copy_from_slice(fr);
        self.aud.extend_from_slice(&f);
        self.pos += FR;
        // Silero, 32 ms chunks; speech from p > vad_on until p <= vad_off
        let (vad_on, vad_off) = (self.m.asr.vad_on, self.m.asr.vad_off);
        self.vbuf.extend_from_slice(&f);
        while self.vbuf.len() >= CHUNK {
            let p = self.m.vad.chunk(&mut self.vst, &self.vbuf[..CHUNK]);
            self.vbuf.drain(..CHUNK);
            self.v_on = p > vad_on || (self.v_on && p > vad_off);
        }
        let voiced = self.v_on;
        self.stream_frame(&f, voiced);
        // end of utterance: the end-of-turn head at 0.24 s of silence, ended at P > 0.5 and frozen at 0.48 s of
        // silence so the re-decode hears the word's end (speech before that cancels it); a "no" is asked again at
        // 0.48 s; or after 3 s of silence anyway
        if voiced {
            self.spoke = true;
            self.eou = false;
            self.unfinished = false;
            self.shared = None;
        } else if self.spoke {
            let q = self.quiet + 1;
            self.quiet = q; // end_sentence reads where the pause began
            if q == PAD {
                if let Some(p) = self.ask_head() {
                    if p > 0.5 {
                        self.eou = true;
                    } else {
                        self.unfinished = true;
                    }
                }
            } else if q == 2 * PAD {
                let mut end = self.eou;
                if !end {
                    if let Some(p) = self.ask_head() {
                        end = p > 0.5;
                        self.unfinished = !end;
                    }
                }
                self.eou = false;
                if end {
                    self.end_sentence();
                }
            } else if q == 75 {
                self.end_sentence();
            }
            self.quiet = q - 1;
        }
        self.quiet = if voiced { 0 } else { self.quiet + 1 };
        self.vf.push(voiced);
        if voiced {
            self.full_dirty = true;
        }
        if self.stoks.len() > self.ntok {
            self.full_dirty = true; // the stream heard something even if the VAD did not say so
        }
        // not on the first moments of a sound: the model guesses whole words from 40 ms of it
        let onset = voiced && self.vf.iter().rev().take(ONSET).any(|v| !v);
        if self.full_dirty
            && !onset
            && (self.pos - self.full_at) as f64 >= self.gap
            && (self.quiet >= PAUSE || self.pos - self.full_at >= self.opt.refine)
            && !(self.quiet >= PAD && self.shared.is_some())
        {
            self.redecode(false);
        }
        self.display();
    }
}

/// What a full pass sees of frames starting at frame `a`: silence before the first speech cut to 1 s, pauses over
/// 1.6 s to 0.8 + 0.8 s (Silero can mark speech ~0.5 s late; ~2 s of leading silence made the model write nothing for a
/// whole sentence), and 0.8 s of silence after. Returns the audio and the original frame of each kept frame.
pub(crate) fn compress(fr: &[f32], v: &[bool], a: i64) -> (Vec<f32>, Vec<i64>) {
    let n = fr.len() / FR as usize;
    let voiced = |i: usize| v.get(i).copied().unwrap_or(false);
    let first = (0..n).find(|&i| voiced(i));
    let mut keep = Vec::new();
    let mut i = 0;
    while i < n {
        if voiced(i) {
            keep.push(i);
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && !voiced(j) {
            j += 1;
        }
        let lead = first.is_none_or(|f| i < f);
        for k in i..j {
            let ok = if lead { j - k <= 25 } else { j - i <= 40 || k - i < 20 || j - k <= 20 };
            if ok || (j == n && k - i < 20) {
                keep.push(k);
            }
        }
        i = j;
    }
    let mut x = Vec::with_capacity(keep.len() * FR as usize + TAIL);
    for &k in &keep {
        x.extend_from_slice(&fr[k * FR as usize..(k + 1) * FR as usize]);
    }
    x.resize(x.len() + TAIL, 0.0);
    (x, keep.into_iter().map(|k| a + k as i64).collect())
}

/// Index j of the longest gap between word j and j + 1.
pub(crate) fn longest_pause(ws: &[W]) -> Option<usize> {
    let mut best = None;
    let mut g = 0.0;
    for j in 0..ws.len().saturating_sub(1) {
        let d = ws[j + 1].t - ws[j].te;
        if d > g {
            g = d;
            best = Some(j);
        }
    }
    best
}

/// A last word the end-of-turn head may still close: no . ? ! or a plain full stop (not "...").
pub(crate) fn open_end(w: &str) -> bool {
    !is_end(w) || (w.ends_with('.') && !w.ends_with("..."))
}

/// The last word of the audio closed: a full stop if the speaker had finished, else "..." (a full stop taken off).
pub(crate) fn close(w: &str, finished: bool) -> String {
    let base = trim_trail(w.trim_end_matches('.'));
    [base, if finished { "." } else { "..." }].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The end-of-turn rules' marks: no mark or a plain full stop is closed; ? ! "..." stay.
    #[test]
    fn closing_marks() {
        for w in ["ideia", "ideia.", "ideia,", "ideia;"] {
            assert!(open_end(w), "{w}");
            assert_eq!(close(w, false), "ideia...", "{w}");
            assert_eq!(close(w, true), "ideia.", "{w}");
        }
        for w in ["ideia?", "ideia!", "ideia...", "ideia…", "«ideia?»"] {
            assert!(!open_end(w), "{w}");
        }
    }
}
