//! A headless run: each fixture loads, builds, steps and drives its garment bones for 240 frames on an app with no
//! window, no GPU and no renderer, and the runs log no WARN and no ERROR. It is the only test in this binary, because a
//! global log subscriber is installed once for the process.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy_drape::{ClothFaults, ClothRuntime};
use common::*;

/// Frames each run lasts.
const FRAMES: u32 = 240;

#[test]
fn two_hundred_forty_frames_of_each_fixture_log_no_warning_and_no_error() {
    let log = Log::install();
    for file in ["cape.glb", "skirt_cape.glb", "traveller.glb"] {
        let mut app = app_with(file);
        assert!(
            update_until(&mut app, |app| runtimes(app) == 1),
            "{file}: the scene never got a ClothRuntime"
        );
        let runtime = app.world_mut().query::<&ClothRuntime>().iter(app.world()).next().unwrap();
        let built = runtime.substeps();
        assert!(runtime.bones().count() > 0, "{file}: the garments have bones to drive");
        for _ in 0..FRAMES {
            app.update();
        }
        let runtime = app.world_mut().query::<&ClothRuntime>().iter(app.world()).next().unwrap();
        assert_eq!(runtime.substeps() - built, u64::from(FRAMES) * 8, "{file}: every frame stepped");
        assert!(runtime.failure().is_none(), "{file}: {:?}", runtime.failure());
        assert!(app.world().resource::<ClothFaults>().all().is_empty(), "{file}");
    }
    let text = log.text();
    let bad: Vec<&str> = text.lines().filter(|l| l.contains(" WARN ") || l.contains("ERROR")).collect();
    assert!(bad.is_empty(), "the runs logged:\n{}", bad.join("\n"));
}
