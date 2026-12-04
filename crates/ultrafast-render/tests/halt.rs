//! What is drawn gets nothing more once it is told to stop, and what is drawn
//! next gets everything again. (For the whole process: a file of its own.)

use std::time::{Duration, Instant};

use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

fn film(op: &str, width: u32) -> Document {
    Document::from_json(&format!(
        r##"{{"version": 1, "format": {{"width": {width}, "height": 36, "fps": 30, "duration": 1}}, "output": "a", "nodes": {{"a": {op}}}}}"##
    ))
    .unwrap()
}

/// A film of `n` soft layers, `width` wide; in one that `changes`, the colour of
/// every layer goes from one to another, so that each must be drawn again.
fn layers(n: usize, width: u32, radius: u32, changes: bool) -> Document {
    let height = width * 9 / 16;
    let mut nodes = String::new();
    let mut names = Vec::new();
    for i in 0..n {
        let color = format!("#{:06x}", i * 7919 % 0xffffff);
        let color = match changes {
            true => {
                let c = i as f32 / n as f32;
                format!(r##"{{"keys": [{{"t": 0, "v": [{c}, 0, 0, 1]}}, {{"t": 1, "v": [0, {c}, 1, 1]}}]}}"##)
            }
            false => format!("\"{color}\""),
        };
        let (w, h) = (width * 3 / 4, height * 3 / 4);
        let (x, y) = (i as u32 * 37 % (width / 4), i as u32 * 91 % (height / 4));
        nodes += &format!(
            r##""n{i}": {{"op": "path", "params": {{"d": "M0 0H{w}L{} {h}Z", "position": [{x}, {y}], "color": {color}}}}},"##,
            w / 2
        );
        nodes += &format!(
            r##""b{i}": {{"op": "blur", "params": {{"radius": {radius}}}, "inputs": {{"source": "n{i}"}}}},"##
        );
        names.push(format!("\"b{i}\""));
    }
    Document::from_json(&format!(
        r##"{{"version": 1, "format": {{"width": {width}, "height": {height}, "fps": 30, "duration": 1}}, "output": "o",
            "nodes": {{{nodes} "o": {{"op": "over", "inputs": [{}]}}}}}}"##,
        names.join(",")
    ))
    .unwrap()
}

/// A film whose every level is the one below it, moved, over itself: what it
/// comes to doubles with each, long before anything is drawn.
fn doubled(levels: usize) -> Document {
    let mut nodes = r##""x0": {"op": "path", "params": {"d": "M0 0H9V9Z"}}"##.to_string();
    for i in 1..=levels {
        let below = i - 1;
        nodes += &format!(
            r##","t{i}": {{"op": "transform", "params": {{"position": [1, {i}]}}, "inputs": {{"source": "x{below}"}}}},
                "x{i}": {{"op": "over", "inputs": ["t{i}", "x{below}"]}}"##
        );
    }
    Document::from_json(&format!(
        r##"{{"version": 1, "format": {{"width": 64, "height": 36, "fps": 30, "duration": 1}}, "output": "x{levels}", "nodes": {{{nodes}}}}}"##
    ))
    .unwrap()
}

/// The same with parts that hold one another.
fn nested(levels: usize) -> Document {
    let mut parts = r##""c0": {"nodes": {"y": {"op": "path", "params": {"d": "M0 0H9V9Z"}}}, "output": "y"}"##.to_string();
    for i in 1..=levels {
        let below = i - 1;
        parts += &format!(
            r##","c{i}": {{"nodes": {{"a": {{"op": "c{below}"}}, "b": {{"op": "c{below}"}}, "o": {{"op": "over", "inputs": ["a", "b"]}}}}, "output": "o"}}"##
        );
    }
    Document::from_json(&format!(
        r##"{{"version": 1, "format": {{"width": 64, "height": 36, "fps": 30, "duration": 1}}, "output": "u",
            "components": {{{parts}}}, "nodes": {{"u": {{"op": "c{levels}"}}}}}}"##
    ))
    .unwrap()
}

#[test]
fn what_is_told_to_stop_gets_nothing_more() {
    let renderer = || {
        Device::new()
            .map_err(|e| e.to_string())
            .and_then(|d| Renderer::new(d).map_err(|e| e.to_string()))
    };
    let mut r = renderer().unwrap();
    let one = film(r##"{"op": "solid", "params": {"color": "#ff0000"}}"##, 64);
    let other = film(
        r##"{"op": "gradient", "params": {"a": "#ff0000", "b": "#0000ff"}}"##,
        320,
    );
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
    let few = layers(40, 64, 4, false);
    let before = r.render_rgba8(&few, 0.0).unwrap().0;
    let mut r = renderer().unwrap();
    ultrafast_gpu::mind(true);
    assert!(r.render_rgba8(&few, 0.0).unwrap().0 == before);
    // And it stops between them, though it was given all it asked for. (Its
    // layers change only their colours, so a draw asks for nothing new, but
    // each must be drawn again: what stays the same comes from what is kept.
    // They are large and few: the driver's work, not what is told to it, takes
    // the time.)
    if r.device().is_cpu() {
        let lots = layers(40, 1280, 40, true);
        let mut t = 0.0;
        let mut draw = |r: &mut Renderer| {
            t += 0.01;
            let begun = Instant::now();
            (r.render_rgba8(&lots, t).map(|_| ()).map_err(|e| e.to_string()), begun)
        };
        draw(&mut r).0.unwrap(); // (its programs and its pictures are made here)
        // (The shortest of three: something else may run beside it.)
        let mut whole = None;
        for _ in 0..3 {
            let (drawn, begun) = draw(&mut r);
            drawn.unwrap();
            let took = begun.elapsed();
            whole = Some(whole.map_or(took, |w: Duration| w.min(took)));
        }
        let whole = whole.unwrap();
        let wait = whole / 4;
        let mut stopped = false;
        for _ in 0..20 {
            let stopper = std::thread::spawn(move || {
                std::thread::sleep(wait);
                ultrafast_gpu::halt("enough");
                Instant::now()
            });
            let (drawn, begun) = draw(&mut r);
            let took = begun.elapsed();
            let told = stopper.join().unwrap();
            ultrafast_gpu::go_on();
            // (In its middle: told after it began, and long before all of it
            // would be drawn. A driver that was given all of it at once says
            // so only at the end, when it has drawn it.)
            let in_the_middle = told > begun && took < whole * 6 / 10;
            if let Err(e) = drawn {
                assert!(e.contains("enough"), "{e}");
                if in_the_middle {
                    stopped = true;
                    break;
                }
                r = renderer().unwrap();
                draw(&mut r).0.unwrap();
            }
        }
        assert!(stopped, "a draw takes {whole:?} and was never stopped in its middle");
        let mut r = renderer().unwrap();
        assert!(r.render_rgba8(&few, 0.0).unwrap().0 == before);
    }
    ultrafast_gpu::mind(false);

    // So does what is made of it before it is drawn, however much that comes to.
    for film in [doubled(60), nested(18)] {
        let mut r = renderer().unwrap();
        let stopper = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(250));
            ultrafast_graph::stop(true);
            ultrafast_gpu::halt("enough of it");
            Instant::now()
        });
        let drawn = r.render_rgba8(&film, 0.0).map(|_| ());
        let ended = Instant::now();
        let told = stopper.join().unwrap();
        assert!(drawn.is_err());
        assert!(
            ended.saturating_duration_since(told) < Duration::from_secs(5),
            "{:?} after it was told",
            ended.saturating_duration_since(told)
        );
        ultrafast_graph::stop(false);
        ultrafast_gpu::go_on();
        let mut r = renderer().unwrap();
        assert!(r.render_rgba8(&few, 0.0).unwrap().0 == r.render_rgba8(&few, 0.0).unwrap().0);
    }
}
