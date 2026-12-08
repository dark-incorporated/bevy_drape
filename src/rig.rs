//! The rig: every array the step reads, validated once.
//!
//! The arrays are those of `ClothRig` in `golem_blender.dressing.xpbd` (Python), and its goldens' README
//! (`tests/golden/README.md` upstream) describes each of them. A [`Rig`] refuses what would make the step
//! index out of bounds or give a different answer from the reference, by name: the rule names are the
//! reference's own (`wrong_shape`, `colour_shares_particle`, ...). The skin arrays of the reference's rig
//! belong to the pose layer, which is not in this crate yet: the step reads a [`crate::Pose`].

use crate::real::Real;
use core::fmt;

/// The arrays of a cloth, as the golden files and the export carry them. Plain data: [`Rig::new`] checks it.
///
/// `N` particles, `D` distance constraints, `S` bend stencils, `T` tethers, `M` max-distance rows, `K`
/// backstop rows, `L` ceiling rows, `C` capsules and `P` spheres.
#[derive(Debug, Clone, PartialEq)]
pub struct RigArrays<T> {
    /// The cloth's name, for refusals.
    pub name: String,
    /// Linear damping, 1/s. `0 <= damping_per_s / 480 < 1`.
    pub damping_per_s: T,
    /// Gravity in the model's axes, m/s^2 (Z is up in the reference's rigs: `[0, 0, -9.81]`).
    pub gravity_mps2: [T; 3],
    /// Rest positions, `N`.
    pub rest: Vec<[T; 3]>,
    /// 1/m in 1/kg, `N`. 0 is a pin.
    pub inverse_mass: Vec<T>,
    /// The two particles of each distance constraint, `D`, in solve order.
    pub distance_pairs: Vec<[u32; 2]>,
    /// Rest lengths, metres, above 0, `D`.
    pub distance_rest_m: Vec<T>,
    /// Compliance alpha, m/N, `D`.
    pub distance_compliance: Vec<T>,
    /// The exclusive end of each colour's run in the `D` rows, ascending, the last `D`.
    pub distance_colour_ends: Vec<u32>,
    /// Particles x0, x1 (the shared edge), x2, x3 (the opposite ones) of each bend stencil, `S`.
    pub bend_ids: Vec<[u32; 4]>,
    /// The stencil weights K0..K3, `S`.
    pub bend_k: Vec<[T; 4]>,
    /// The rest residual `sum K_i x_i` at rest, `S`.
    pub bend_rest_m: Vec<[T; 3]>,
    /// Compliance alpha, m/N, `S`.
    pub bend_compliance: Vec<T>,
    /// As `distance_colour_ends`, over the `S` rows.
    pub bend_colour_ends: Vec<u32>,
    /// A free particle of each tether, `T` (every free particle, once).
    pub tether_particle: Vec<u32>,
    /// Its anchor, a pin, `T`.
    pub tether_anchor: Vec<u32>,
    /// The longest it may be from its anchor, metres, above 0, `T`.
    pub tether_length_m: Vec<T>,
    /// Particles with a max-distance sphere, `M`: none, or every free particle once.
    pub max_distance_particle: Vec<u32>,
    /// The sphere's radius around the particle's skinned position, above 0, `M`.
    pub max_distance_m: Vec<T>,
    /// Particles with a backstop, `K`: none, or every free particle once.
    pub backstop_particle: Vec<u32>,
    /// The backstop's offset b, metres, 0 or more, `K`.
    pub backstop_offset_m: Vec<T>,
    /// Free particles a skinned layer worn over the cloth covers, each once, `L` (spec 4.3, `Ladvien/golem_mcp`
    /// issue 327). Each has a backstop row: the stack shares the room between the two surfaces (the pinch rule,
    /// [`crate::kernel`]). The ceiling's plane comes with the pose.
    pub ceiling_particle: Vec<u32>,
    /// How far inside the layer's surface each must stay, metres, 0 or more, `L`. The stack reads it; the step does not.
    pub ceiling_standoff_m: Vec<T>,
    /// Radius of each capsule at its end `a`, above 0, `C`. Its end points come with the pose.
    pub capsule_radius_a_m: Vec<T>,
    /// Radius of each capsule at its end `b`, above 0, `C`: a tapered capsule is the hull of the two end spheres
    /// (equal radii make a round one).
    pub capsule_radius_b_m: Vec<T>,
    /// Radius of each sphere, above 0, `P`. Its centre comes with the pose.
    pub sphere_radius_m: Vec<T>,
}

/// Which rule a rig broke. [`RigRule::name`] is the reference's name for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RigRule {
    /// An array has the wrong number of rows.
    WrongShape,
    /// A NaN or an infinity.
    NonFinite,
    /// An inverse mass below 0.
    NegativeInverseMass,
    /// No particle is a pin.
    NoPin,
    /// Every particle is a pin.
    NoFreeParticle,
    /// A particle index is not below `N`.
    IndexOutOfRange,
    /// A rest length below 0.
    NegativeRestLength,
    /// A rest length of 0.
    ZeroRestLength,
    /// A compliance below 0.
    NegativeCompliance,
    /// A constraint names one particle twice.
    DegenerateConstraint,
    /// Colour ends that do not ascend strictly to the row count.
    ColourEndsInvalid,
    /// A colour holds one particle twice.
    ColourSharesParticle,
    /// A free particle has no tether.
    MissingTether,
    /// A tether on a pin.
    TetherOnPinnedParticle,
    /// A tether anchored at a free particle.
    TetherAnchorNotPinned,
    /// A tether length of 0 or less.
    NonPositiveTetherLength,
    /// A particle named twice in the tethers, the max-distance rows or the backstop rows.
    DuplicateEntry,
    /// Max-distance rows for some free particles but not all.
    MaxDistanceIncomplete,
    /// A max-distance radius of 0 or less.
    NonPositiveMaxDistance,
    /// Backstop rows for some free particles but not all.
    BackstopIncomplete,
    /// A backstop offset, or a ceiling's standoff, below 0.
    NegativeBackstopOffset,
    /// A ceiling row on a pin.
    CeilingOnPinnedParticle,
    /// Ceiling rows on a cloth with no backstop: the pinch rule shares the room between the two.
    CeilingWithoutBackstop,
    /// Ceiling rows and a ceiling surface with no triangle.
    CeilingSurfaceMissing,
    /// A capsule or sphere radius of 0 or less.
    NonPositiveColliderRadius,
    /// Damping outside `0 <= damping_per_s / 480 < 1`.
    DampingOutOfRange,
}

impl RigRule {
    /// The reference's name for the rule.
    pub fn name(self) -> &'static str {
        match self {
            Self::WrongShape => "wrong_shape",
            Self::NonFinite => "non_finite",
            Self::NegativeInverseMass => "negative_inverse_mass",
            Self::NoPin => "no_pin",
            Self::NoFreeParticle => "no_free_particle",
            Self::IndexOutOfRange => "index_out_of_range",
            Self::NegativeRestLength => "negative_rest_length",
            Self::ZeroRestLength => "zero_rest_length",
            Self::NegativeCompliance => "negative_compliance",
            Self::DegenerateConstraint => "degenerate_constraint",
            Self::ColourEndsInvalid => "colour_ends_invalid",
            Self::ColourSharesParticle => "colour_shares_particle",
            Self::MissingTether => "missing_tether",
            Self::TetherOnPinnedParticle => "tether_on_pinned_particle",
            Self::TetherAnchorNotPinned => "tether_anchor_not_pinned",
            Self::NonPositiveTetherLength => "non_positive_tether_length",
            Self::DuplicateEntry => "duplicate_entry",
            Self::MaxDistanceIncomplete => "max_distance_incomplete",
            Self::NonPositiveMaxDistance => "non_positive_max_distance",
            Self::BackstopIncomplete => "backstop_incomplete",
            Self::NegativeBackstopOffset => "negative_backstop_offset",
            Self::CeilingOnPinnedParticle => "ceiling_on_pinned_particle",
            Self::CeilingWithoutBackstop => "ceiling_without_backstop",
            Self::CeilingSurfaceMissing => "ceiling_surface_missing",
            Self::NonPositiveColliderRadius => "non_positive_collider_radius",
            Self::DampingOutOfRange => "damping_out_of_range",
        }
    }
}

/// A rig the step refuses: the cloth, the rule, and what broke it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RigError {
    /// The cloth's name.
    pub cloth: String,
    /// The rule broken.
    pub rule: RigRule,
    /// The array, row and value.
    pub detail: String,
}

impl fmt::Display for RigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cloth {:?}: {}: {}", self.cloth, self.rule.name(), self.detail)
    }
}

impl std::error::Error for RigError {}

/// A validated, immutable cloth. Build it with [`Rig::new`]; the step reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct Rig<T> {
    arrays: RigArrays<T>,
}

impl<T: Real> Rig<T> {
    /// Checks `arrays` and takes them.
    pub fn new(arrays: RigArrays<T>) -> Result<Self, RigError> {
        validate(&arrays)?;
        Ok(Self { arrays })
    }

    /// The validated arrays.
    pub fn arrays(&self) -> &RigArrays<T> {
        &self.arrays
    }

    /// The number of particles.
    pub fn particle_count(&self) -> usize {
        self.arrays.rest.len()
    }

    /// The same cloth in another float type, every array rounded once to the nearest value (round to nearest,
    /// ties to even), as the evaluator and the export do for `f32`.
    pub fn cast<U: Real>(&self) -> Result<Rig<U>, RigError> {
        let a = &self.arrays;
        let v1 = |s: &[T]| s.iter().map(|&x| U::from_f64(x.to_f64())).collect::<Vec<U>>();
        let v3 = |s: &[[T; 3]]| s.iter().map(|r| r.map(|x| U::from_f64(x.to_f64()))).collect::<Vec<[U; 3]>>();
        let v4 = |s: &[[T; 4]]| s.iter().map(|r| r.map(|x| U::from_f64(x.to_f64()))).collect::<Vec<[U; 4]>>();
        Rig::new(RigArrays {
            name: a.name.clone(),
            damping_per_s: U::from_f64(a.damping_per_s.to_f64()),
            gravity_mps2: a.gravity_mps2.map(|x| U::from_f64(x.to_f64())),
            rest: v3(&a.rest),
            inverse_mass: v1(&a.inverse_mass),
            distance_pairs: a.distance_pairs.clone(),
            distance_rest_m: v1(&a.distance_rest_m),
            distance_compliance: v1(&a.distance_compliance),
            distance_colour_ends: a.distance_colour_ends.clone(),
            bend_ids: a.bend_ids.clone(),
            bend_k: v4(&a.bend_k),
            bend_rest_m: v3(&a.bend_rest_m),
            bend_compliance: v1(&a.bend_compliance),
            bend_colour_ends: a.bend_colour_ends.clone(),
            tether_particle: a.tether_particle.clone(),
            tether_anchor: a.tether_anchor.clone(),
            tether_length_m: v1(&a.tether_length_m),
            max_distance_particle: a.max_distance_particle.clone(),
            max_distance_m: v1(&a.max_distance_m),
            backstop_particle: a.backstop_particle.clone(),
            backstop_offset_m: v1(&a.backstop_offset_m),
            ceiling_particle: a.ceiling_particle.clone(),
            ceiling_standoff_m: v1(&a.ceiling_standoff_m),
            capsule_radius_a_m: v1(&a.capsule_radius_a_m),
            capsule_radius_b_m: v1(&a.capsule_radius_b_m),
            sphere_radius_m: v1(&a.sphere_radius_m),
        })
    }
}

fn validate<T: Real>(a: &RigArrays<T>) -> Result<(), RigError> {
    let refuse = |rule: RigRule, detail: String| RigError { cloth: a.name.clone(), rule, detail };
    let n = a.rest.len();
    let same = |what: &str, len: usize, expected: usize, of: &str| {
        if len == expected {
            Ok(())
        } else {
            Err(refuse(RigRule::WrongShape, format!("{what} has {len} rows, but {of} is {expected}")))
        }
    };

    // Damping, gravity, rest and the inverse masses.
    if !a.damping_per_s.is_finite() || a.gravity_mps2.iter().any(|g| !g.is_finite()) {
        return Err(refuse(RigRule::NonFinite, "damping_per_s or gravity_mps2 is not finite".into()));
    }
    let damping = a.damping_per_s * T::from_f64(crate::SUBSTEP_S);
    if !(damping >= T::ZERO && damping < T::ONE) {
        return Err(refuse(
            RigRule::DampingOutOfRange,
            format!("damping_per_s {:?} must satisfy 0 <= damping_per_s / 480 < 1", a.damping_per_s),
        ));
    }
    same("inverse_mass", a.inverse_mass.len(), n, "the particle count (rest)")?;
    same(
        "capsule_radius_b_m",
        a.capsule_radius_b_m.len(),
        a.capsule_radius_a_m.len(),
        "the capsule count (capsule_radius_a_m)",
    )?;
    if a.rest.iter().flatten().any(|x| !x.is_finite()) {
        return Err(refuse(RigRule::NonFinite, "rest holds a NaN or an infinity".into()));
    }
    if a.inverse_mass.iter().any(|w| !w.is_finite()) {
        return Err(refuse(RigRule::NonFinite, "inverse_mass holds a NaN or an infinity".into()));
    }
    if let Some(i) = a.inverse_mass.iter().position(|&w| w < T::ZERO) {
        return Err(refuse(
            RigRule::NegativeInverseMass,
            format!("particle {i} has a negative inverse mass"),
        ));
    }
    let free: Vec<bool> = a.inverse_mass.iter().map(|&w| w > T::ZERO).collect();
    let free_count = free.iter().filter(|&&f| f).count();
    if free_count == n {
        return Err(refuse(RigRule::NoPin, "no particle has inverse mass 0: nothing holds the cloth".into()));
    }
    if free_count == 0 {
        return Err(refuse(
            RigRule::NoFreeParticle,
            "every particle is a pin: there is nothing to simulate".into(),
        ));
    }

    let index = |array: &str, i: u32| {
        if (i as usize) < n {
            Ok(())
        } else {
            Err(refuse(RigRule::IndexOutOfRange, format!("{array} names particle {i}, but there are {n}")))
        }
    };

    // Distance constraints.
    let d = a.distance_pairs.len();
    same("distance_rest_m", a.distance_rest_m.len(), d, "distance_pairs")?;
    same("distance_compliance", a.distance_compliance.len(), d, "distance_pairs")?;
    for (row, pair) in a.distance_pairs.iter().enumerate() {
        index("distance_pairs", pair[0])?;
        index("distance_pairs", pair[1])?;
        if pair[0] == pair[1] {
            return Err(refuse(
                RigRule::DegenerateConstraint,
                format!("distance constraint {row} joins particle {} to itself", pair[0]),
            ));
        }
    }
    if a.distance_rest_m.iter().chain(&a.distance_compliance).any(|x| !x.is_finite()) {
        return Err(refuse(RigRule::NonFinite, "a distance rest length or compliance is not finite".into()));
    }
    if let Some(row) = a.distance_rest_m.iter().position(|&r| r < T::ZERO) {
        return Err(refuse(
            RigRule::NegativeRestLength,
            format!("distance constraint {row} has a negative rest length"),
        ));
    }
    if let Some(row) = a.distance_rest_m.iter().position(|&r| r == T::ZERO) {
        return Err(refuse(
            RigRule::ZeroRestLength,
            format!("distance constraint {row} has a rest length of 0"),
        ));
    }
    if a.distance_compliance.iter().any(|&c| c < T::ZERO) {
        return Err(refuse(
            RigRule::NegativeCompliance,
            "a distance constraint has a negative compliance".into(),
        ));
    }
    colours(&refuse, "distance_colour_ends", &a.distance_colour_ends, &a.distance_pairs, n)?;

    // Bend stencils.
    let s = a.bend_ids.len();
    same("bend_k", a.bend_k.len(), s, "bend_ids")?;
    same("bend_rest_m", a.bend_rest_m.len(), s, "bend_ids")?;
    same("bend_compliance", a.bend_compliance.len(), s, "bend_ids")?;
    for ids in &a.bend_ids {
        for &i in ids {
            index("bend_ids", i)?;
        }
        if (0..4).any(|j| (0..j).any(|k| ids[j] == ids[k])) {
            return Err(refuse(
                RigRule::DegenerateConstraint,
                format!("a bend stencil names a particle twice: {ids:?}"),
            ));
        }
    }
    if a.bend_k
        .iter()
        .flatten()
        .chain(a.bend_rest_m.iter().flatten())
        .chain(&a.bend_compliance)
        .any(|x| !x.is_finite())
    {
        return Err(refuse(RigRule::NonFinite, "a bend weight, residual or compliance is not finite".into()));
    }
    if a.bend_compliance.iter().any(|&c| c < T::ZERO) {
        return Err(refuse(RigRule::NegativeCompliance, "a bend stencil has a negative compliance".into()));
    }
    colours(&refuse, "bend_colour_ends", &a.bend_colour_ends, &a.bend_ids, n)?;

    // Tethers: one for every free particle, anchored at a pin.
    let t = a.tether_particle.len();
    same("tether_anchor", a.tether_anchor.len(), t, "tether_particle")?;
    same("tether_length_m", a.tether_length_m.len(), t, "tether_particle")?;
    for (&i, &anchor) in a.tether_particle.iter().zip(&a.tether_anchor) {
        index("tether_particle", i)?;
        index("tether_anchor", anchor)?;
        if !free[i as usize] {
            return Err(refuse(
                RigRule::TetherOnPinnedParticle,
                format!("particle {i} is a pin and has a tether"),
            ));
        }
        if free[anchor as usize] {
            return Err(refuse(
                RigRule::TetherAnchorNotPinned,
                format!("the anchor {anchor} of particle {i} is free"),
            ));
        }
    }
    if a.tether_length_m.iter().any(|x| !x.is_finite()) {
        return Err(refuse(RigRule::NonFinite, "a tether length is not finite".into()));
    }
    if a.tether_length_m.iter().any(|&l| l <= T::ZERO) {
        return Err(refuse(RigRule::NonPositiveTetherLength, "a tether length is 0 or less".into()));
    }
    let tethered = cover(&refuse, "tether_particle", &a.tether_particle, &free)?;
    if let Some(i) = tethered.iter().zip(&free).position(|(&t, &f)| f && !t) {
        return Err(refuse(
            RigRule::MissingTether,
            format!(
                "free particle {i} has no tether ({t} tethers for {free_count} free particles); tethers are mandatory"
            ),
        ));
    }

    // Max distance and backstop: none, or every free particle.
    let m = a.max_distance_particle.len();
    same("max_distance_m", a.max_distance_m.len(), m, "max_distance_particle")?;
    for &i in &a.max_distance_particle {
        index("max_distance_particle", i)?;
    }
    if m > 0 {
        let covered = cover(&refuse, "max_distance_particle", &a.max_distance_particle, &free)?;
        if m != free_count || covered.iter().zip(&free).any(|(&c, &f)| c != f) {
            return Err(refuse(
                RigRule::MaxDistanceIncomplete,
                format!("max_distance names {m} particles, not exactly the {free_count} free ones, or none"),
            ));
        }
    }
    if a.max_distance_m.iter().any(|x| !x.is_finite()) {
        return Err(refuse(RigRule::NonFinite, "a max-distance radius is not finite".into()));
    }
    if a.max_distance_m.iter().any(|&r| r <= T::ZERO) {
        return Err(refuse(RigRule::NonPositiveMaxDistance, "a max-distance radius is 0 or less".into()));
    }
    let k = a.backstop_particle.len();
    same("backstop_offset_m", a.backstop_offset_m.len(), k, "backstop_particle")?;
    for &i in &a.backstop_particle {
        index("backstop_particle", i)?;
    }
    if k > 0 {
        let covered = cover(&refuse, "backstop_particle", &a.backstop_particle, &free)?;
        if k != free_count || covered.iter().zip(&free).any(|(&c, &f)| c != f) {
            return Err(refuse(
                RigRule::BackstopIncomplete,
                format!("backstop names {k} particles, not exactly the {free_count} free ones, or none"),
            ));
        }
    }
    if a.backstop_offset_m.iter().any(|x| !x.is_finite()) {
        return Err(refuse(RigRule::NonFinite, "a backstop offset is not finite".into()));
    }
    if a.backstop_offset_m.iter().any(|&b| b < T::ZERO) {
        return Err(refuse(RigRule::NegativeBackstopOffset, "a backstop offset is negative".into()));
    }

    // Ceiling: free particles, each once, each with a backstop row.
    same("ceiling_standoff_m", a.ceiling_standoff_m.len(), a.ceiling_particle.len(), "ceiling_particle")?;
    for &i in &a.ceiling_particle {
        index("ceiling_particle", i)?;
    }
    cover(&refuse, "ceiling_particle", &a.ceiling_particle, &free)?;
    if let Some(&i) = a.ceiling_particle.iter().find(|&&i| !free[i as usize]) {
        return Err(refuse(
            RigRule::CeilingOnPinnedParticle,
            format!("particle {i} is a pin and has a ceiling row"),
        ));
    }
    if !a.ceiling_particle.is_empty() && k == 0 {
        return Err(refuse(
            RigRule::CeilingWithoutBackstop,
            "a ceiling pinches against the backstop, and this cloth has none".into(),
        ));
    }
    if a.ceiling_standoff_m.iter().any(|x| !x.is_finite()) {
        return Err(refuse(RigRule::NonFinite, "a ceiling's standoff is not finite".into()));
    }
    if a.ceiling_standoff_m.iter().any(|&s| s < T::ZERO) {
        return Err(refuse(RigRule::NegativeBackstopOffset, "a ceiling's standoff is negative".into()));
    }

    // Colliders.
    for (name, radii) in [
        ("capsule_radius_a_m", &a.capsule_radius_a_m),
        ("capsule_radius_b_m", &a.capsule_radius_b_m),
        ("sphere_radius_m", &a.sphere_radius_m),
    ] {
        if radii.iter().any(|x| !x.is_finite()) {
            return Err(refuse(RigRule::NonFinite, format!("{name} holds a NaN or an infinity")));
        }
        if radii.iter().any(|&r| r <= T::ZERO) {
            return Err(refuse(
                RigRule::NonPositiveColliderRadius,
                format!("a radius in {name} is 0 or less"),
            ));
        }
    }
    Ok(())
}

/// Marks the particles `rows` names, refusing one named twice.
fn cover(
    refuse: &impl Fn(RigRule, String) -> RigError,
    array: &str,
    rows: &[u32],
    free: &[bool],
) -> Result<Vec<bool>, RigError> {
    let mut seen = vec![false; free.len()];
    for &i in rows {
        // The caller has checked every index against the particle count.
        if core::mem::replace(&mut seen[i as usize], true) {
            return Err(refuse(RigRule::DuplicateEntry, format!("{array} names particle {i} twice")));
        }
    }
    Ok(seen)
}

/// Colour ends must ascend strictly to the row count, and no colour may hold a particle twice.
fn colours<R: AsRef<[u32]>>(
    refuse: &impl Fn(RigRule, String) -> RigError,
    array: &str,
    ends: &[u32],
    rows: &[R],
    n: usize,
) -> Result<(), RigError> {
    let count = rows.len();
    if count == 0 {
        return if ends.is_empty() {
            Ok(())
        } else {
            Err(refuse(
                RigRule::ColourEndsInvalid,
                format!("{array} must be empty for no constraints, got {ends:?}"),
            ))
        };
    }
    let ascending = ends.windows(2).all(|w| w[0] < w[1]);
    if ends.is_empty() || !ascending || ends[0] == 0 || ends[ends.len() - 1] as usize != count {
        return Err(refuse(
            RigRule::ColourEndsInvalid,
            format!("{array} must ascend strictly and end at the constraint count {count}, got {ends:?}"),
        ));
    }
    // `stamp[i]` is the one-based colour that last held particle `i`.
    let mut stamp = vec![0usize; n];
    let mut start = 0usize;
    for (colour, &end) in ends.iter().enumerate() {
        for (row, ids) in rows.iter().enumerate().take(end as usize).skip(start) {
            for &i in ids.as_ref() {
                if core::mem::replace(&mut stamp[i as usize], colour + 1) == colour + 1 {
                    return Err(refuse(
                        RigRule::ColourSharesParticle,
                        format!("{array}: colour {colour} holds particle {i} twice (row {row})"),
                    ));
                }
            }
        }
        start = end as usize;
    }
    Ok(())
}
