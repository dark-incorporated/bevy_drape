//! A headless run: the skirt-and-cape fixture loads, builds and steps for 240 frames on an app with no window, no GPU
//! and no renderer, and the run logs no WARN and no ERROR. It is the only test in this binary, because a global log
//! subscriber is installed once for the process.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy_drape::{ClothFaults, ClothRuntime};
use common::*;

/// Frames the run lasts.
const FRAMES: u32 = 240;

#[test]
fn two_hundred_forty_frames_log_no_warning_and_no_error() {
    let log = Log::install();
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
    let text = log.text();
    let bad: Vec<&str> = text.lines().filter(|l| l.contains(" WARN ") || l.contains("ERROR")).collect();
    assert!(bad.is_empty(), "the run logged:\n{}", bad.join("\n"));
}
