//! A headless run: the skirt-and-cape fixture loads, builds and steps for 240 frames on an app with no window, no GPU
//! and no renderer, and the run logs no WARN and no ERROR. It is the only test in this binary, because a global log
//! subscriber is installed once for the process.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::log::tracing::subscriber::set_global_default;
use bevy::log::tracing_subscriber::{self, fmt::MakeWriter};
use bevy_drape::{ClothFaults, ClothRuntime};
use common::*;
use std::io::Write;
use std::sync::{Arc, Mutex};

/// Frames the run lasts.
const FRAMES: u32 = 240;

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for Log {
    type Writer = Log;
    fn make_writer(&'a self) -> Log {
        self.clone()
    }
}

#[test]
fn two_hundred_forty_frames_log_no_warning_and_no_error() {
    let log = Log::default();
    set_global_default(tracing_subscriber::fmt().with_writer(log.clone()).with_ansi(false).finish()).unwrap();
    let mut app = app_with("skirt_cape.glb");
    assert!(update_until(&mut app, |app| runtimes(app) == 1), "the scene never got a ClothRuntime");
    let built = app.world_mut().query::<&ClothRuntime>().iter(app.world()).next().unwrap().substeps();
    for _ in 0..FRAMES {
        app.update();
    }
    let runtime = app.world_mut().query::<&ClothRuntime>().iter(app.world()).next().unwrap();
    assert_eq!(runtime.substeps() - built, u64::from(FRAMES) * 8, "every frame stepped");
    assert!(runtime.failure().is_none());
    assert!(app.world().resource::<ClothFaults>().all().is_empty());
    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    let bad: Vec<&str> = text.lines().filter(|l| l.contains(" WARN ") || l.contains("ERROR")).collect();
    assert!(bad.is_empty(), "the run logged:\n{}", bad.join("\n"));
}
