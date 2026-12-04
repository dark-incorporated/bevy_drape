//! A malformed extension is logged once with `error!`, naming the cloth, the rule and the field, and the garment
//! loads without its cloth. It is the only test in this binary, because a global log subscriber is installed once
//! for the process.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

use bevy::asset::Assets;
use bevy::ecs::prelude::Entity;
use bevy::log::tracing::subscriber::set_global_default;
use bevy::log::tracing_subscriber::{self, fmt::MakeWriter};
use bevy::mesh::{Mesh, Mesh3d};
use bevy_drape::{ClothCharacter, ClothFaults, ClothRuntime, ClothTimestep};
use common::*;
use std::io::Write;
use std::sync::{Arc, Mutex};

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
fn a_negative_inverse_mass_is_one_error_and_a_garment_without_cloth() {
    let log = Log::default();
    set_global_default(tracing_subscriber::fmt().with_writer(log.clone()).with_ansi(false).finish()).unwrap();
    // `particles.inverseMass` is accessor 10 of the cape fixture: make its type the wrong one (a UNSIGNED_INT).
    let bytes = tampered("cape.glb", |json| {
        let accessor = cloth(json)["particles"]["inverseMass"].as_u64().unwrap() as usize;
        json["accessors"][accessor]["componentType"] = 5125.into();
    });
    let dir = std::env::temp_dir().join(format!("bevy_drape_refusal_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("broken.glb"), bytes).unwrap();
    let mut app = app_in(&dir, "broken.glb", 1, ClothTimestep::Fixed(STEP_S));
    // The garment still loads: its mesh is in the asset store with its skin, and a mesh entity draws it.
    assert!(
        update_until(&mut app, |app| {
            app.world_mut().query::<&Mesh3d>().iter(app.world()).next().is_some()
        }),
        "the garment must load without the cloth"
    );
    for _ in 0..30 {
        app.update();
    }
    let meshes = app.world().resource::<Assets<Mesh>>();
    assert!(
        meshes.iter().any(|(_, m)| m.attribute(Mesh::ATTRIBUTE_JOINT_INDEX).is_some()),
        "the garment keeps its skin"
    );
    assert!(app.world_mut().query::<(Entity, &ClothCharacter)>().iter(app.world()).next().is_none());
    assert_eq!(runtimes(&mut app), 0);
    assert!(app.world_mut().query::<&ClothRuntime>().iter(app.world()).next().is_none());
    let faults = app.world().resource::<ClothFaults>().all();
    assert_eq!(faults.len(), 1, "{faults:?}");
    assert_eq!(faults[0].rule, "accessor_type_mismatch");
    assert_eq!(faults[0].cloth, "garment_0_cape");
    assert!(faults[0].detail.contains("particles.inverseMass"), "{}", faults[0].detail);
    let text = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    let errors: Vec<&str> = text.lines().filter(|l| l.contains("ERROR")).collect();
    assert_eq!(errors.len(), 1, "{text}");
    for needle in [
        "DARKINC_xpbd_cloth",
        "accessor_type_mismatch",
        "particles.inverseMass",
        "garment_0_cape",
        "broken.glb",
    ] {
        assert!(errors[0].contains(needle), "the error does not name {needle}: {}", errors[0]);
    }
    std::fs::remove_dir_all(&dir).ok();
}
