//! Buffers that what runs on the GPU works in.

use super::*;

/// Bytes a [`Bench`] has at first where more than one may work in it.
const LEAST: usize = 4 << 20;
/// One of so many bytes or more goes before a larger one takes its place.
const LARGE: usize = 128 << 20;

/// A buffer that runs work in, each in a place of its own: those that don't
/// need each other run side by side then. When it is full its places are given
/// out again, from its start on.
#[derive(Default)]
pub(crate) struct Bench {
    buf: Option<Buffer>,
    used: usize,
    /// The frame that its places were given out in.
    frame: u64,
}

/// So many bytes of a [`Bench`], from one on.
#[derive(Clone)]
pub(crate) struct Place {
    buf: Buffer,
    at: usize,
    len: usize,
}

impl Bench {
    /// Places for so many bytes each. `most`: it grows to so many bytes before
    /// it gives places out again.
    pub fn places<const N: usize>(
        &mut self,
        device: &Device,
        frame: u64,
        most: usize,
        bytes: [u64; N],
        list: &mut CommandList,
    ) -> Result<[Place; N], GpuError> {
        let bytes = bytes.map(|b| (b as usize).max(4).next_multiple_of(256));
        let all: usize = bytes.iter().sum();
        let has = self.buf.as_ref().map_or(0, |b| b.len());
        let anew = self.frame != frame;
        if all + if anew { 0 } else { self.used } > has && has < most.max(all) {
            // (The old one goes first: both at once may not fit. The frames before
            // this one that the GPU still draws hold it too: they are waited for,
            // if this one hasn't used it as well.)
            self.buf = None;
            if anew && has >= LARGE {
                device.reclaim();
            }
            // With some to spare, in no more than a kernel can read.
            let spare = (all + all / 4).min(device.max_buffer() as usize).max(all);
            let more = (has * 2).max(all * 2).max(LEAST).min(most).max(spare);
            self.buf = Some(device.create_private_buffer(more.next_multiple_of(1 << 16))?);
            self.used = 0;
        }
        let buf = self.buf.as_ref().expect("made");
        if anew || self.used + all > buf.len() {
            list.again(buf);
            self.used = 0;
        }
        self.frame = frame;
        Ok(bytes.map(|len| {
            self.used += len;
            Place {
                buf: buf.clone(),
                at: self.used - len,
                len,
            }
        }))
    }

    /// GPU bytes it holds.
    pub fn bytes(&self) -> u64 {
        self.buf.as_ref().map_or(0, |b| b.len() as u64)
    }
}

impl Place {
    /// It as a kernel's buffer.
    pub fn bind(&self) -> BufferBinding<'_> {
        BufferBinding::Part(&self.buf, self.at, self.len)
    }

    /// Where so many threadgroups are said, at this byte of it.
    pub fn counted(&self, at: usize) -> Option<(&Buffer, usize)> {
        Some((&self.buf, self.at + at))
    }

    /// Sets its first bytes to zero.
    pub fn clear(&self, bytes: u64, list: &mut CommandList) {
        list.clear_part(&self.buf, self.at, bytes as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ultrafast_gpu::{Kernel, Order};

    const SIDE: u32 = 32;
    const PICTURES: usize = 6;
    /// Words of a place, and how many there are where parts of a buffer are
    /// worked in, and where new places are given out.
    const WORDS: usize = 64;
    const PARTS: usize = 5;
    const NEW: usize = 40;

    /// Paints a picture of two others and of a buffer's words from [5] on:
    /// what is right or left of the middle ([6]), or all of it.
    const MIX: &str = "
RWStructuredBuffer<uint> B3;
[shader(\"compute\")]
[numthreads(8, 8, 1)]
void ENTRY_POINT(uint3 id: SV_DispatchThreadID) {
    if (P[6] != 0.0 && (id.x < 16) != (P[6] > 0.0)) return;
    uint a = uint(T0.Load(int3(int2(id.xy), 0)).x), b = uint(T1.Load(int3(int2(id.yx), 0)).x);
    uint c = B3[uint(P[5]) + (id.y * 32 + id.x) % 64] % 1021;
    OUT.Store(id.xy, float4((a * 3 + b * 5 + c * 7 + uint(P[4])) % 1021, 0.0, 0.0, 1.0));
}
";
    /// Goes on with the numbers in B3 by those of B4 from [5] on.
    const WORK: &str = "
RWStructuredBuffer<uint> B3;
RWStructuredBuffer<uint> B4;
[shader(\"compute\")]
[numthreads(64, 1, 1)]
void ENTRY_POINT(uint3 id: SV_DispatchThreadID) {
    B3[id.x] = B3[id.x] * 31 + B4[uint(P[5]) + (id.x * 7) % 64] + uint(P[4]);
}
";
    /// Puts numbers in B3 from [5] on.
    const PUT: &str = "
RWStructuredBuffer<uint> B3;
[shader(\"compute\")]
[numthreads(64, 1, 1)]
void ENTRY_POINT(uint3 id: SV_DispatchThreadID) {
    B3[uint(P[5]) + id.x] = (id.x + 1) * uint(P[4]);
}
";

    /// Where a command finds its numbers.
    #[derive(Debug, Clone, Copy)]
    enum From {
        Whole,
        Part(usize),
        /// The same, but nobody is told which one.
        AnyPart(usize),
        New(usize),
    }

    #[derive(Debug, Clone, Copy)]
    enum Do {
        Mix(usize, [usize; 2], From),
        /// The same in two halves, side by side.
        Halves(usize, [usize; 2], From),
        /// In a part, or in all of the buffer that is only used whole.
        Work(Option<usize>, From),
        Put(usize),
        /// The new places are given out from the first on again.
        Again,
        ClearPart(usize),
        /// Some of a part, but nobody is told of which one.
        ClearAnyPart(usize),
        ClearWhole(usize),
        Copy(usize, usize),
    }

    struct Bed {
        device: Device,
        stand_in: Texture,
        tools: [Kernel; 3],
        pictures: Vec<Texture>,
        whole: Buffer,
        parts: Buffer,
        new: Buffer,
    }

    impl Bed {
        fn new(r: &Renderer) -> Bed {
            let device = r.device.clone();
            let desc = TextureDesc {
                width: SIDE,
                height: SIDE,
                format: PixelFormat::Rgba16Float,
                cpu_readable: false,
            };
            let zeros = vec![0u8; (SIDE * SIDE * 8) as usize];
            let picture = |_| device.upload_texture(desc, &zeros).unwrap();
            let buffer = |places: usize| {
                let bytes = places * WORDS * 4;
                device.create_buffer(bytes, Some(&vec![0; bytes])).unwrap()
            };
            let tool = |(name, code): (&str, &str)| r.kernels.tool(name, code).unwrap();
            Bed {
                stand_in: r.placeholder.clone(),
                tools: [("mix", MIX), ("work", WORK), ("put", PUT)].map(tool),
                pictures: (0..PICTURES).map(picture).collect(),
                whole: buffer(1),
                parts: buffer(PARTS),
                new: buffer(NEW),
                device,
            }
        }

        fn record(&self, n: usize, what: Do, list: &mut CommandList) {
            let from = |f: From| match f {
                From::Whole => (BufferBinding::Read(&self.whole, 0), 0),
                From::Part(k) => (BufferBinding::Part(&self.parts, k * WORDS * 4, WORDS * 4), 0),
                From::AnyPart(k) => (BufferBinding::Read(&self.parts, 0), k * WORDS),
                From::New(k) => (BufferBinding::Read(&self.new, 0), k * WORDS),
            };
            let none = BufferBinding::Data(&[0; 16]);
            let mut p = vec![0.0f32; 7];
            p[4] = (n % 1000) as f32;
            let row = Some((WORDS as u32, 1));
            match what {
                Do::Mix(to, [a, b], f) | Do::Halves(to, [a, b], f) => {
                    let sides: &[f32] = if matches!(what, Do::Mix(..)) {
                        &[0.0]
                    } else {
                        &[1.0, -1.0]
                    };
                    for (k, side) in sides.iter().enumerate() {
                        let (numbers, at) = from(f);
                        (p[5], p[6]) = (at as f32, *side);
                        let of = [&self.pictures[a], &self.pictures[b]];
                        let b = Bindings {
                            buffers: &[none, none, numbers],
                            beside: k > 0,
                            ..Default::default()
                        };
                        list.dispatch_ex(&self.tools[0], &self.pictures[to], &of, &p, b);
                    }
                }
                Do::Work(to, f) => {
                    let to = match to {
                        Some(k) => from(From::Part(k)).0,
                        None => BufferBinding::Buffer(&self.whole),
                    };
                    let (numbers, at) = from(f);
                    p[5] = at as f32;
                    let b = Bindings {
                        buffers: &[none, none, to, numbers],
                        grid: row,
                        ..Default::default()
                    };
                    list.dispatch_ex(&self.tools[1], &self.stand_in, &[], &p, b);
                }
                Do::Put(k) => {
                    p[5] = (k * WORDS) as f32;
                    let b = Bindings {
                        buffers: &[none, none, BufferBinding::New(&self.new)],
                        grid: row,
                        ..Default::default()
                    };
                    list.dispatch_ex(&self.tools[2], &self.stand_in, &[], &p, b);
                }
                Do::Again => list.again(&self.new),
                Do::ClearPart(k) => list.clear_part(&self.parts, k * WORDS * 4, WORDS * 4),
                Do::ClearAnyPart(k) => list.clear_buffer_range(&self.parts, k * WORDS * 4, 64),
                Do::ClearWhole(k) => list.clear_buffer_range(&self.whole, k * 16, 64),
                Do::Copy(a, b) => list.copy_texture(&self.pictures[a], &self.pictures[b]),
            }
        }

        /// All there is in it.
        fn holds(&self) -> Vec<Vec<u8>> {
            let buffers = [&self.whole, &self.parts, &self.new].map(|b| self.device.read_buffer(b, b.len()));
            let picture = |t: &Texture| {
                let to = TextureDesc {
                    cpu_readable: true,
                    ..t.desc()
                };
                let to = self.device.create_texture(to).unwrap();
                let mut list = self.device.begin().unwrap();
                list.copy_texture(t, &to);
                list.submit().wait().unwrap();
                self.device.readback(&to).unwrap()
            };
            let pictures = self.pictures.iter().map(picture);
            buffers.into_iter().chain(pictures).collect()
        }
    }

    /// Commands that use the same things in every way there is, all in one
    /// list, leave what they leave one after the other.
    #[test]
    fn a_list_does_what_its_commands_do_in_turn() {
        let r = Renderer::new(Device::new().unwrap()).unwrap();
        let mut seed = 11u64;
        let mut any = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let mut all = Vec::new();
        // (How many of the new places have something in them since they were
        // given out last.)
        let mut put = 0;
        for _ in 0..3000 {
            let from = match any(7) {
                0 | 1 => From::Whole,
                2 | 3 => From::Part(any(PARTS)),
                4 => From::AnyPart(any(PARTS)),
                _ if put == 0 => From::Whole,
                _ => From::New(any(put)),
            };
            let to = any(PICTURES);
            let of = [1, 2].map(|k| (to + k + any(PICTURES - 2)) % PICTURES);
            let of = of.map(|k| if k == to { (k + 1) % PICTURES } else { k });
            all.push(match any(13) {
                0..4 => Do::Mix(to, of, from),
                4 => Do::Halves(to, of, from),
                5 | 6 => match from {
                    From::Whole => Do::Work(Some(any(PARTS)), from),
                    From::Part(k) | From::AnyPart(k) => Do::Work((any(2) == 0).then_some((k + 1) % PARTS), from),
                    From::New(_) => Do::Work((any(2) == 0).then_some(any(PARTS)), from),
                },
                7 | 8 if put == NEW => {
                    put = 0;
                    Do::Again
                }
                7 | 8 => {
                    put += 1;
                    Do::Put(put - 1)
                }
                9 => Do::ClearPart(any(PARTS)),
                10 => Do::ClearWhole(any(12)),
                11 => Do::ClearAnyPart(any(PARTS)),
                _ => Do::Copy(of[0], to),
            });
        }
        let run = |at_once: usize, order: Order| {
            let bed = Bed::new(&r);
            bed.device.set_order(order);
            for (k, some) in all.chunks(at_once).enumerate() {
                let mut list = bed.device.begin().unwrap();
                for (n, what) in some.iter().enumerate() {
                    bed.record(k * at_once + n, *what, &mut list);
                }
                list.submit().wait().unwrap();
            }
            bed.holds()
        };
        let one_by_one = run(1, Order::InTurn);
        assert!(one_by_one.iter().all(|b| b.iter().any(|v| *v != 0)));
        for at_once in [7, 300, 3000] {
            for order in [Order::Together, Order::Backwards, Order::InTurn] {
                assert!(run(at_once, order) == one_by_one, "{at_once} at once, {order:?}");
            }
        }
    }
}
