//! Writes the baked model: `bake <en-es-it-pt.tzf> <silero_vad.onnx> <out.bin>` (see tools/bake.sh).

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [tzf, onnx, out] = args.as_slice() else {
        eprintln!("usage: bake <en-es-it-pt.tzf> <silero_vad.onnx> <out.bin>");
        std::process::exit(2);
    };
    let read = |p: &str| std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    let baked = faster_tinyasr::bake(&read(tzf), &read(onnx)).unwrap_or_else(|e| panic!("{e}"));
    std::fs::write(out, &baked).unwrap_or_else(|e| panic!("{out}: {e}"));
    println!("{out}: {:.1} MiB", baked.len() as f64 / (1 << 20) as f64);
}
