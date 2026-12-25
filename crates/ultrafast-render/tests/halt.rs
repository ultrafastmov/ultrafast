//! What is drawn gets nothing more once it is told to stop, and what is drawn
//! next gets everything again. (For the whole process: a file of its own.)

ultrafast_test_cache::own!();

use std::time::{Duration, Instant};

use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;
use ultrafast_render::plan::GroupKind;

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
    let mut parts =
        r##""c0": {"nodes": {"y": {"op": "path", "params": {"d": "M0 0H9V9Z"}}}, "output": "y"}"##.to_string();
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

/// A film of `n` rough outlines that boil, each moving, `r` px across: what
/// stacks make of it before anything is drawn (each outline cut at each moment
/// of the shutter, and the frame's data) grows with how long the outlines are.
fn boiling(n: usize, r: u32) -> Document {
    let mut nodes = String::new();
    let mut names = Vec::new();
    for i in 0..n {
        let (x, y) = ((i * 37 % 64) as i64 - 32, (i * 91 % 36) as i64 - 18);
        nodes += &format!(
            r##""k{i}": {{"op": "path", "params": {{"d": "M0 0C{r} 0 {r} {r} 0 {r}C-{r} {r} -{r} 0 0 0Z", "rough": [1, 0.5],
                "boil": 24, "color": "#{:06x}", "position": {{"keys": [[0, [{x}, {y}]], [1, [{}, {}]]]}}}}}},"##,
            i * 7919 % 0xffffff,
            x + 30,
            y + 20
        );
        names.push(format!("\"k{i}\""));
    }
    Document::from_json(&format!(
        r##"{{"version": 1, "format": {{"width": 64, "height": 36, "fps": 30, "duration": 1, "motion_blur": {{"samples": 16, "shutter": 0.5}}}},
            "output": "o", "nodes": {{{nodes} "o": {{"op": "over", "inputs": [{}]}}}}}}"##,
        names.join(",")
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

    // Stacks stop in the middle too, while they make what they draw: their
    // outlines, cut at each moment of the shutter, and the frame's data may
    // come to much more than its pictures. And what was stopped leaves nothing
    // that the next frame trusts: it is drawn as by a renderer of its own.
    // (What the GPU was given is drawn to its end, as anything is. On a card
    // the making is nearly all of a draw; on a driver on the CPU it is a fifth
    // or less. So the stop is aimed at the making, as long as the renderer says
    // it took, and there are so many outlines that it takes tens of
    // milliseconds in a release build: they are cut on every core, and while
    // they are, the thread that tells the stop waits for one. On CI's macOS
    // runners, of three cores, a thread asked to sleep 2 ms told it 8 ms late
    // as a rule and up to 60; the draw then ended 5 to 14 ms later. Of 64
    // outlines, made in 8 to 30 ms, a try was told in time 1 in 9, and no try
    // of 20 in one run. Of 128, made in 20 to 60 ms, 4 in 10. Longer outlines
    // make it no longer: it is their number that counts. (Not more: 256 need
    // 321 MiB in one buffer, and Metal reads 256.))
    let film = boiling(128, 10_000);
    let stacked = || {
        let mut r = renderer().unwrap();
        r.set_whole(true);
        r.set_stacks(true);
        r
    };
    let mut r = stacked();
    let mut t = 0.0;
    let mut draw = |r: &mut Renderer| {
        t += 0.01;
        let begun = Instant::now();
        let drawn = r.render_rgba8(&film, t).map_err(|e| e.to_string());
        (
            drawn.map(|(_, report)| Duration::from_secs_f64(report.cpu_encode_ms / 1000.0)),
            begun,
        )
    };
    draw(&mut r).0.unwrap();
    let groups = &r.plan().unwrap().groups;
    assert!(groups.iter().any(|g| g.kind == GroupKind::Stack));
    // (The shortest of three, of the whole draw and of the making.)
    let (mut whole, mut making) = (Duration::MAX, Duration::MAX);
    for _ in 0..3 {
        let (drawn, begun) = draw(&mut r);
        making = making.min(drawn.unwrap());
        whole = whole.min(begun.elapsed());
    }
    let wait = making / 4;
    let mut stopped = None;
    // (Each try that missed: when it was told after it began, and when it
    // ended, or that it was drawn whole.)
    let mut missed = Vec::new();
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
        // (In its middle: told after it began, and ended before the making
        // would have been done, as a draw not stopped while it made what it
        // draws never does. How soon a stop is seen depends on the machine:
        // on two CPUs, 1 to 5 ms after it was told, of a making of 10 to 14.)
        if let Err(e) = drawn {
            assert!(e.contains("enough"), "{e}");
            if told > begun && took < making {
                stopped = Some(took);
                break;
            }
            missed.push(format!(
                "told at {:?}, ended at {took:?}",
                told.saturating_duration_since(begun)
            ));
        } else {
            missed.push("drawn whole".to_string());
        }
    }
    assert!(
        stopped.is_some(),
        "a draw takes {whole:?}, {making:?} of it making what it draws, and was never stopped while it made it: {missed:?}"
    );
    eprintln!(
        "stacks: a draw takes {whole:?}, {making:?} of it making what it draws; one told to stop after {wait:?} ended after {:?}",
        stopped.unwrap()
    );
    let again = r.render_rgba8(&film, 0.5).unwrap().0;
    assert!(again == stacked().render_rgba8(&film, 0.5).unwrap().0);
}
