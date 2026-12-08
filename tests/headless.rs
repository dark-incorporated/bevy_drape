//! A headless run: each fixture loads, builds, steps and drives its garment bones for 240 frames on an app with no
//! window, no GPU and no renderer, and the runs log no WARN and no ERROR. It is the only test in this binary, because a
//! global log subscriber is installed once for the process. The cape is run a second time with a ceiling (spec 4.3:
//! a shell 3 cm outside the skin, every free particle a row), which the game poses from the skeleton every frame.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy_drape::{ClothFaults, ClothRuntime, ClothTimestep};
use common::*;

/// Frames each run lasts.
const FRAMES: u32 = 240;

#[test]
fn two_hundred_forty_frames_of_each_fixture_log_no_warning_and_no_error() {
    let log = Log::install();
    let ceiling = std::env::temp_dir().join(format!("bevy_drape-headless-{}", std::process::id()));
    std::fs::create_dir_all(&ceiling).unwrap();
    std::fs::write(ceiling.join("cape_ceiling.glb"), with_ceiling("cape.glb", 0.03, 0.005)).unwrap();
    let runs = [
        (fixtures(), "cape.glb"),
        (fixtures(), "skirt_cape.glb"),
        (fixtures(), "traveller.glb"),
        (ceiling.clone(), "cape_ceiling.glb"),
    ];
    for (dir, file) in runs {
        let mut app = app_in(&dir, file, 1, ClothTimestep::Fixed(STEP_S));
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
    std::fs::remove_dir_all(&ceiling).unwrap();
    let text = log.text();
    let bad: Vec<&str> = text.lines().filter(|l| l.contains(" WARN ") || l.contains("ERROR")).collect();
    assert!(bad.is_empty(), "the runs logged:\n{}", bad.join("\n"));
}
