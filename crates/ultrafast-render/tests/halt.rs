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
}
