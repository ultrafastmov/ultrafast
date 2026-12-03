//! What is drawn gets nothing more once it is told to stop, and what is drawn
//! next gets everything again. (For the whole process: a file of its own.)

use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

fn film(op: &str, width: u32) -> Document {
    Document::from_json(&format!(
        r##"{{"version": 1, "format": {{"width": {width}, "height": 36, "fps": 30, "duration": 1}}, "output": "a", "nodes": {{"a": {op}}}}}"##
    ))
    .unwrap()
}

#[test]
fn what_is_told_to_stop_gets_nothing_more() {
    let renderer = || Device::new().map_err(|e| e.to_string()).and_then(|d| Renderer::new(d).map_err(|e| e.to_string()));
    let mut r = renderer().unwrap();
    let one = film(r##"{"op": "solid", "params": {"color": "#ff0000"}}"##, 64);
    let other = film(r##"{"op": "gradient", "params": {"a": "#ff0000", "b": "#0000ff"}}"##, 320);
    let before = r.render_rgba8(&one, 0.0).unwrap().0;
    assert_eq!(ultrafast_gpu::halted(), None);
    ultrafast_gpu::halt("too much of it");
    let e = r.render_rgba8(&other, 0.0).err().expect("refused").to_string();
    assert!(e.contains("too much of it"), "{e}");
    assert_eq!(ultrafast_gpu::halted().as_deref(), Some("too much of it"));
    assert!(renderer().err().expect("refused").contains("too much of it"));
    ultrafast_gpu::go_on();
    assert_eq!(ultrafast_gpu::halted(), None);
    let mut r = renderer().unwrap();
    assert_eq!(r.render_rgba8(&one, 0.0).unwrap().0, before);
    r.render_rgba8(&other, 0.0).unwrap();

    // What may be told to stop is drawn in small pieces by a driver on the
    // CPU, and is the same picture.
    let many = |n: usize| {
        let mut nodes = String::new();
        let mut layers = Vec::new();
        for i in 0..n {
            let (x, y) = (i * 37 % 1800, i * 91 % 1000);
            nodes += &format!(r##""n{i}": {{"op": "path", "params": {{"d": "M0 0H90L45 90Z", "position": [{x}, {y}], "color": "#{:06x}"}}}},"##, i * 7919 % 0xffffff);
            nodes += &format!(r##""b{i}": {{"op": "blur", "params": {{"radius": 4}}, "inputs": {{"source": "n{i}"}}}},"##);
            layers.push(format!("\"b{i}\""));
        }
        Document::from_json(&format!(
            r##"{{"version": 1, "format": {{"width": 640, "height": 360, "fps": 30, "duration": 1}}, "output": "o",
                "nodes": {{{nodes} "o": {{"op": "over", "inputs": [{}]}}}}}}"##,
            layers.join(",")
        ))
        .unwrap()
    };
    let (few, lots) = (many(40), many(400));
    let before = r.render_rgba8(&few, 0.0).unwrap().0;
    let mut r = renderer().unwrap();
    ultrafast_gpu::mind(true);
    assert!(r.render_rgba8(&few, 0.0).unwrap().0 == before);
    // And it stops between them, though it was given all it asked for.
    if r.device().is_cpu() {
        let begun = std::time::Instant::now();
        r.render_rgba8(&lots, 0.0).unwrap();
        let whole = begun.elapsed();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(whole / 4);
            ultrafast_gpu::halt("enough");
        });
        let mut e = None;
        for k in 0..40 {
            if let Err(why) = r.render_rgba8(&lots, 0.01 * k as f64) {
                e = Some(why.to_string());
                break;
            }
        }
        stopper.join().unwrap();
        assert!(e.as_ref().is_some_and(|e| e.contains("enough")), "{e:?}");
        ultrafast_gpu::go_on();
        let mut r = renderer().unwrap();
        assert!(r.render_rgba8(&few, 0.0).unwrap().0 == before);
    }
    ultrafast_gpu::mind(false);
}
