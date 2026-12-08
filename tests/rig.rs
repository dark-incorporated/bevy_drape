//! A rig the step cannot run safely is refused by name, and the name is the reference's. Each case breaks a valid
//! rig in one way and expects that rule; a second test checks that the table names every rule the crate has.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy_drape::{ClothSim, Pose, Rig, RigArrays, RigRule, State, StepError};

/// Particle 0 is a pin; 1, 2 and 3 hang from it. Two distance rows in two colours, one bend stencil, a tether each.
fn valid() -> RigArrays<f64> {
    RigArrays {
        name: "table".into(),
        damping_per_s: 2.0,
        gravity_mps2: [0.0, 0.0, -9.81],
        rest: vec![[0.0, 0.0, 0.0], [0.0, 0.0, -0.1], [0.1, 0.0, -0.1], [0.1, 0.0, -0.2]],
        inverse_mass: vec![0.0, 100.0, 100.0, 100.0],
        distance_pairs: vec![[0, 1], [2, 3], [1, 2]],
        distance_rest_m: vec![0.1, 0.1, 0.1],
        distance_compliance: vec![1e-6; 3],
        distance_colour_ends: vec![2, 3],
        bend_ids: vec![[1, 2, 0, 3]],
        bend_k: vec![[1.0, 1.0, -1.0, -1.0]],
        bend_rest_m: vec![[0.0; 3]],
        bend_compliance: vec![0.1],
        bend_colour_ends: vec![1],
        tether_particle: vec![1, 2, 3],
        tether_anchor: vec![0, 0, 0],
        tether_length_m: vec![0.11, 0.15, 0.25],
        max_distance_particle: vec![],
        max_distance_m: vec![],
        backstop_particle: vec![],
        backstop_offset_m: vec![],
        ceiling_particle: vec![],
        ceiling_standoff_m: vec![],
        capsule_radius_m: vec![0.05],
        sphere_radius_m: vec![0.05],
    }
}

type Break = fn(&mut RigArrays<f64>);

const CASES: [(RigRule, Break); 25] = [
    (RigRule::WrongShape, |a| a.inverse_mass.pop().map(drop).unwrap()),
    (RigRule::NonFinite, |a| a.rest[1][2] = f64::NAN),
    (RigRule::NegativeInverseMass, |a| a.inverse_mass[2] = -1.0),
    (RigRule::NoPin, |a| a.inverse_mass[0] = 1.0),
    (RigRule::NoFreeParticle, |a| a.inverse_mass = vec![0.0; 4]),
    (RigRule::IndexOutOfRange, |a| a.distance_pairs[2] = [2, 4]),
    (RigRule::NegativeRestLength, |a| a.distance_rest_m[1] = -0.1),
    (RigRule::ZeroRestLength, |a| a.distance_rest_m[1] = 0.0),
    (RigRule::NegativeCompliance, |a| a.bend_compliance[0] = -1.0),
    (RigRule::DegenerateConstraint, |a| a.distance_pairs[0] = [1, 1]),
    (RigRule::ColourEndsInvalid, |a| a.distance_colour_ends = vec![2, 2, 3]),
    (RigRule::ColourSharesParticle, |a| a.distance_colour_ends = vec![3]),
    (RigRule::MissingTether, |a| {
        a.tether_particle.pop();
        a.tether_anchor.pop();
        a.tether_length_m.pop();
    }),
    (RigRule::TetherOnPinnedParticle, |a| a.tether_particle[0] = 0),
    (RigRule::TetherAnchorNotPinned, |a| a.tether_anchor[2] = 1),
    (RigRule::NonPositiveTetherLength, |a| a.tether_length_m[0] = 0.0),
    (RigRule::DuplicateEntry, |a| a.tether_particle[1] = 1),
    (RigRule::MaxDistanceIncomplete, |a| {
        a.max_distance_particle = vec![1];
        a.max_distance_m = vec![0.1];
    }),
    (RigRule::NonPositiveMaxDistance, |a| {
        a.max_distance_particle = vec![1, 2, 3];
        a.max_distance_m = vec![0.1, 0.0, 0.1];
    }),
    (RigRule::BackstopIncomplete, |a| {
        a.backstop_particle = vec![1, 2];
        a.backstop_offset_m = vec![0.0; 2];
    }),
    (RigRule::NegativeBackstopOffset, |a| {
        a.backstop_particle = vec![1, 2, 3];
        a.backstop_offset_m = vec![0.0, -0.01, 0.0];
    }),
    (RigRule::NonPositiveColliderRadius, |a| a.sphere_radius_m[0] = 0.0),
    (RigRule::DampingOutOfRange, |a| a.damping_per_s = 480.0),
    (RigRule::CeilingOnPinnedParticle, |a| {
        a.backstop_particle = vec![1, 2, 3];
        a.backstop_offset_m = vec![0.0; 3];
        a.ceiling_particle = vec![0];
        a.ceiling_standoff_m = vec![0.0];
    }),
    (RigRule::CeilingWithoutBackstop, |a| {
        a.ceiling_particle = vec![1];
        a.ceiling_standoff_m = vec![0.0];
    }),
];

#[test]
fn a_valid_rig_is_accepted() {
    Rig::new(valid()).unwrap();
}

#[test]
fn every_broken_rig_is_refused_by_the_rule_it_breaks() {
    for (rule, breaker) in CASES {
        let mut arrays = valid();
        breaker(&mut arrays);
        let error = Rig::new(arrays).expect_err(rule.name());
        assert_eq!(error.rule, rule, "{error}");
        assert_eq!(error.cloth, "table");
        assert!(error.to_string().contains(rule.name()), "{error}");
    }
}

#[test]
fn the_table_names_every_rule() {
    // A new `RigRule` makes this match fail to compile until the table above has a case for it.
    fn index(rule: RigRule) -> usize {
        match rule {
            RigRule::WrongShape => 0,
            RigRule::NonFinite => 1,
            RigRule::NegativeInverseMass => 2,
            RigRule::NoPin => 3,
            RigRule::NoFreeParticle => 4,
            RigRule::IndexOutOfRange => 5,
            RigRule::NegativeRestLength => 6,
            RigRule::ZeroRestLength => 7,
            RigRule::NegativeCompliance => 8,
            RigRule::DegenerateConstraint => 9,
            RigRule::ColourEndsInvalid => 10,
            RigRule::ColourSharesParticle => 11,
            RigRule::MissingTether => 12,
            RigRule::TetherOnPinnedParticle => 13,
            RigRule::TetherAnchorNotPinned => 14,
            RigRule::NonPositiveTetherLength => 15,
            RigRule::DuplicateEntry => 16,
            RigRule::MaxDistanceIncomplete => 17,
            RigRule::NonPositiveMaxDistance => 18,
            RigRule::BackstopIncomplete => 19,
            RigRule::NegativeBackstopOffset => 20,
            RigRule::NonPositiveColliderRadius => 21,
            RigRule::DampingOutOfRange => 22,
            RigRule::CeilingOnPinnedParticle => 23,
            RigRule::CeilingWithoutBackstop => 24,
            // The kernel's, not the rig's: `Kernel::new` refuses ceiling rows given no surface.
            RigRule::CeilingSurfaceMissing => 25,
        }
    }
    let mut seen = [false; 26];
    seen[index(RigRule::CeilingSurfaceMissing)] = true;
    for (rule, _) in CASES {
        seen[index(rule)] = true;
    }
    assert!(seen.iter().all(|&s| s), "a rule has no case");
}

#[test]
fn a_frame_with_a_state_or_pose_that_does_not_fit_is_refused() {
    let rig = Rig::new(valid()).unwrap();
    let pose = Pose::zeros(&rig);
    let mut state = State::at_rest(&rig);
    let mut sim = ClothSim::new(rig.clone());

    state.v.pop();
    assert!(matches!(sim.step_frame(&mut state, &pose, &pose), Err(StepError::State { .. })));

    let mut state = State::at_rest(&rig);
    let mut short = pose.clone();
    short.capsule_a.clear();
    assert!(matches!(sim.step_frame(&mut state, &pose, &short), Err(StepError::Pose { which: "last", .. })));
    assert!(matches!(sim.step_frame(&mut state, &short, &pose), Err(StepError::Pose { which: "first", .. })));
}

#[test]
fn casting_a_rig_to_f32_rounds_each_value_once_and_widening_it_back_is_exact() {
    let rig = Rig::new(valid()).unwrap();
    let narrow: Rig<f32> = rig.cast().unwrap();
    let a = narrow.arrays();
    assert_eq!(a.distance_rest_m[0], 0.1_f32);
    assert_eq!(a.distance_compliance[0], 1e-6_f32);
    let wide: Rig<f64> = narrow.cast().unwrap();
    assert_eq!(wide.arrays().distance_rest_m[0], f64::from(0.1_f32));
}
