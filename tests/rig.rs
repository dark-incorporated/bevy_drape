//! A rig the step cannot run safely is refused by name, and the name is the reference's. Each case breaks a valid
//! rig in one way and expects that rule. The rules only the stack can check (a ceiling's surface, and the backstop
//! row a ceiling pinches against) are refused by `Kernel::new`: a second table breaks a valid stack in one way each.
//! A third test checks that the two tables name every rule the crate has.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use bevy_drape::kernel::{CeilingInput, ClothInput, Kernel, KernelError, SimRead};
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
        capsule_radius_a_m: vec![0.05],
        capsule_radius_b_m: vec![0.03],
        sphere_radius_m: vec![0.05],
    }
}

type Break = fn(&mut RigArrays<f64>);

const CASES: [(RigRule, Break); 28] = [
    (RigRule::WrongShape, |a| a.inverse_mass.pop().map(drop).unwrap()),
    (RigRule::WrongShape, |a| a.capsule_radius_b_m.push(0.03)),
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
    (RigRule::NegativeBackstopOffset, |a| {
        a.backstop_particle = vec![1, 2, 3];
        a.backstop_offset_m = vec![0.0; 3];
        a.ceiling_particle = vec![1, 2];
        a.ceiling_standoff_m = vec![0.005, -0.005];
    }),
    (RigRule::NonPositiveColliderRadius, |a| a.sphere_radius_m[0] = 0.0),
    (RigRule::NonPositiveColliderRadius, |a| a.capsule_radius_b_m[0] = 0.0),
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

/// A stack the kernel builds: `skirt` (the valid rig), then `cape` (the valid rig with a backstop row on every free
/// particle, each reading the skirt's one triangle, and a ceiling on every free particle: two triangles over four
/// vertices, wound inward).
fn valid_stack() -> Vec<ClothInput<f64, ()>> {
    let skirt = ClothInput {
        name: "skirt".into(),
        cloth: (),
        rig: RigArrays { name: "skirt".into(), ..valid() },
        triangles: vec![[1, 2, 3]],
        skin_rows: None,
        sim_rows: vec![],
        ceiling: None,
    };
    let cape = ClothInput {
        name: "cape".into(),
        cloth: (),
        rig: RigArrays {
            name: "cape".into(),
            backstop_particle: vec![1, 2, 3],
            backstop_offset_m: vec![0.0; 3],
            ceiling_particle: vec![1, 2, 3],
            ceiling_standoff_m: vec![0.005; 3],
            ..valid()
        },
        triangles: vec![[1, 2, 3]],
        skin_rows: None,
        sim_rows: (0..3)
            .map(|row| SimRead { row, cloth: 0, triangle: 0, weights: [1.0 / 3.0; 3], standoff: 0.005 })
            .collect(),
        ceiling: Some(CeilingInput {
            triangles: vec![[0, 2, 1], [0, 3, 2]],
            rest: vec![[-0.1, 0.05, 0.05], [0.2, 0.05, 0.05], [0.2, 0.05, -0.3], [-0.1, 0.05, -0.3]],
            pick_band: 0.01,
            normal_area_min: 1e-12,
        }),
    };
    vec![skirt, cape]
}

type BreakStack = fn(&mut ClothInput<f64, ()>);

/// Each breaks the cape of [`valid_stack`].
const KERNEL_CASES: [(RigRule, BreakStack); 5] = [
    (RigRule::CeilingSurfaceMissing, |c| c.ceiling = None),
    (RigRule::CeilingSurfaceMissing, |c| c.ceiling.as_mut().unwrap().triangles.clear()),
    (RigRule::IndexOutOfRange, |c| c.ceiling.as_mut().unwrap().triangles[1] = [0, 3, 4]),
    (RigRule::DegenerateConstraint, |c| c.ceiling.as_mut().unwrap().triangles[0] = [0, 2, 0]),
    // Particle 3's backstop row reads neither the skin nor a cloth, so its ceiling has nothing to pinch against.
    (RigRule::CeilingWithoutBackstop, |c| {
        c.sim_rows.pop();
    }),
];

#[test]
fn a_valid_rig_is_accepted() {
    Rig::new(valid()).unwrap();
    Kernel::new(valid_stack(), None).unwrap();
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
fn every_broken_stack_is_refused_by_the_kernel_under_the_rule_it_breaks() {
    for (case, (rule, breaker)) in KERNEL_CASES.into_iter().enumerate() {
        let mut stack = valid_stack();
        breaker(&mut stack[1]);
        let Err(KernelError::Rig(error)) = Kernel::new(stack, None) else {
            panic!("case {case}: the kernel did not refuse the rig ({})", rule.name());
        };
        assert_eq!(error.rule, rule, "case {case}: {error}");
        assert_eq!(error.cloth, "cape");
        assert!(error.to_string().contains(rule.name()), "{error}");
    }
}

#[test]
fn the_table_names_every_rule() {
    // A new `RigRule` makes this match fail to compile until one of the tables above has a case for it.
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
            RigRule::CeilingSurfaceMissing => 25,
        }
    }
    let mut seen = [false; 26];
    for (rule, _) in CASES {
        seen[index(rule)] = true;
    }
    for (rule, _) in KERNEL_CASES {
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
