//! The baked model format: the runtime's own structures written out in order, every array 64-byte aligned and already
//! in the layout the kernels read, so "loading" is pointing into the binary's read-only data. Nothing is parsed into
//! new memory, and the weights stay file-backed pages the OS can share between processes.

use std::borrow::Cow;

/// An array of the model: borrowed from the binary (baked) or owned (while converting).
pub type Buf<T> = Cow<'static, [T]>;

const ALIGN: usize = 64;

/// Plain numbers an array may hold.
pub trait Pod: Copy + 'static {}
impl Pod for u8 {}
impl Pod for i8 {}
impl Pod for u32 {}
impl Pod for f32 {}

pub struct Reader {
    b: &'static [u8],
    pos: usize,
}

impl Reader {
    /// `b` must start at a 64-byte boundary.
    pub fn new(b: &'static [u8]) -> Reader {
        assert!(b.as_ptr() as usize % ALIGN == 0, "baked model: misaligned");
        Reader { b, pos: 0 }
    }

    fn take(&mut self, n: usize) -> &'static [u8] {
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        s
    }

    fn slice<T: Pod>(&mut self) -> &'static [T] {
        let n = usize::get(self);
        self.pos = self.pos.next_multiple_of(ALIGN);
        let bytes = self.take(n * size_of::<T>());
        // SAFETY: the start is 64-byte aligned (`new`, and the padding above), `bytes` holds exactly n values, every bit
        // pattern is a valid T (`Pod`), and the data lives as long as the program.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().cast(), n)
        }
    }

    pub fn finished(&self) -> bool {
        self.pos == self.b.len()
    }
}

#[cfg(feature = "bake")]
#[derive(Default)]
pub struct Writer(pub Vec<u8>);

#[cfg(feature = "bake")]
impl Writer {
    fn slice<T: Pod>(&mut self, v: &[T]) {
        v.len().put(self);
        self.0.resize(self.0.len().next_multiple_of(ALIGN), 0);
        // SAFETY: T is plain data (`Pod`); the bytes of v are read as they are (little-endian targets only, checked in
        // lib.rs).
        #[allow(unsafe_code)]
        let b = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), size_of_val(v)) };
        self.0.extend_from_slice(b);
    }
}

pub trait Blob: Sized {
    #[cfg(feature = "bake")]
    fn put(&self, w: &mut Writer);
    fn get(r: &mut Reader) -> Self;
}

macro_rules! number {
    ($($t:ty => $as:ty),*) => {$(
        impl Blob for $t {
            #[cfg(feature = "bake")]
            fn put(&self, w: &mut Writer) {
                w.0.extend_from_slice(&(*self as $as).to_le_bytes());
            }
            fn get(r: &mut Reader) -> Self {
                <$as>::from_le_bytes(r.take(size_of::<$as>()).try_into().unwrap()) as $t
            }
        }
    )*};
}
number!(usize => u64, u32 => u32, u8 => u8, f32 => f32);

impl Blob for bool {
    #[cfg(feature = "bake")]
    fn put(&self, w: &mut Writer) {
        (*self as u8).put(w);
    }
    fn get(r: &mut Reader) -> Self {
        u8::get(r) != 0
    }
}

impl<T: Pod> Blob for Buf<T> {
    #[cfg(feature = "bake")]
    fn put(&self, w: &mut Writer) {
        w.slice(self);
    }
    fn get(r: &mut Reader) -> Self {
        Cow::Borrowed(r.slice())
    }
}

impl Blob for String {
    #[cfg(feature = "bake")]
    fn put(&self, w: &mut Writer) {
        w.slice(self.as_bytes());
    }
    fn get(r: &mut Reader) -> Self {
        String::from_utf8(r.slice::<u8>().to_vec()).expect("baked model: text")
    }
}

impl<T: Blob> Blob for Vec<T> {
    #[cfg(feature = "bake")]
    fn put(&self, w: &mut Writer) {
        self.len().put(w);
        self.iter().for_each(|v| v.put(w));
    }
    fn get(r: &mut Reader) -> Self {
        (0..usize::get(r)).map(|_| T::get(r)).collect()
    }
}

impl<T: Blob> Blob for Option<T> {
    #[cfg(feature = "bake")]
    fn put(&self, w: &mut Writer) {
        self.is_some().put(w);
        if let Some(v) = self {
            v.put(w);
        }
    }
    fn get(r: &mut Reader) -> Self {
        bool::get(r).then(|| T::get(r))
    }
}

impl<A: Blob, B: Blob> Blob for (A, B) {
    #[cfg(feature = "bake")]
    fn put(&self, w: &mut Writer) {
        self.0.put(w);
        self.1.put(w);
    }
    fn get(r: &mut Reader) -> Self {
        let a = A::get(r);
        (a, B::get(r))
    }
}

/// `Blob` for a struct: its fields in the order given.
macro_rules! blob {
    ($t:ident { $($f:ident),* $(,)? }) => {
        impl $crate::blob::Blob for $t {
            #[cfg(feature = "bake")]
            fn put(&self, w: &mut $crate::blob::Writer) {
                let $t { $($f),* } = self;
                $( $crate::blob::Blob::put($f, w); )*
            }
            fn get(r: &mut $crate::blob::Reader) -> Self {
                $( let $f = $crate::blob::Blob::get(r); )*
                $t { $($f),* }
            }
        }
    };
}
pub(crate) use blob;
