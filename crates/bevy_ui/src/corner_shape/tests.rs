use super::*;
use crate::{
    update_border_radius, BorderRadius, ComputedNode, ComputedUiRenderTargetInfo, Node,
    UiGlobalTransform, ValContext,
};
use bevy_ecs::prelude::*;

// Independent exact dyadic oracle: every finite positive f32 is an integer
// number of 2^-149 units. Five words cover that integer and a two-value sum.
fn units(value: f32) -> [u64; 5] {
    let bits = value.to_bits();
    let exponent = bits >> 23;
    let mantissa = (bits & 0x7f_ffff) | if exponent == 0 { 0 } else { 1 << 23 };
    let shift = exponent.saturating_sub(1);
    let mut result = [0; 5];
    let index = (shift / 64) as usize;
    let offset = shift % 64;
    result[index] = u64::from(mantissa) << offset;
    if offset > 40 {
        result[index + 1] = u64::from(mantissa) >> (64 - offset);
    }
    result
}

fn exact_sum_order(a: f32, b: f32, c: f32) -> Ordering {
    let mut sum = units(a);
    let other = units(b);
    let mut carry = 0;
    for index in 0..5 {
        let value = u128::from(sum[index]) + u128::from(other[index]) + carry;
        sum[index] = value as u64;
        carry = value >> 64;
    }
    sum.iter().rev().cmp(units(c).iter().rev())
}

fn sole(reach: Vec2) -> ResolvedBorderRadius {
    ResolvedBorderRadius { top_left: reach, ..ResolvedBorderRadius::ZERO }
}

fn cubic_point(segment: usize, t: f64) -> [f64; 2] {
    let k = f64::from(1.5286648_f32);
    let points = [
        [[0., k], [0., f64::from(1.0884932_f32)], [0., f64::from(0.868407_f32)],
            [f64::from(0.07491141_f32), f64::from(0.631494_f32)]],
        [[f64::from(0.07491141_f32), f64::from(0.631494_f32)],
            [f64::from(0.16906_f32), f64::from(0.372824_f32)],
            [f64::from(0.372824_f32), f64::from(0.16906_f32)],
            [f64::from(0.631494_f32), f64::from(0.07491141_f32)]],
        [[f64::from(0.631494_f32), f64::from(0.07491141_f32)],
            [f64::from(0.868407_f32), 0.], [f64::from(1.0884932_f32), 0.], [k, 0.]],
    ];
    let u = 1. - t;
    core::array::from_fn(|axis| {
        (u * u * u * points[segment][0][axis]
            + 3. * u * u * t * points[segment][1][axis]
            + 3. * u * t * t * points[segment][2][axis]
            + t * t * t * points[segment][3][axis]) / k
    })
}

// This oracle inverts the original cubic, without the implementation's
// implicit polynomials, fixed coefficient tables, or integer classifier.
fn cubic_cut(y: f64) -> f64 {
    if y >= 1. { return 0.; }
    if y <= 0. { return 1.; }
    let segment = if y >= cubic_point(0, 1.)[1] { 0 }
        else if y >= cubic_point(1, 1.)[1] { 1 } else { 2 };
    let mut low = 0.;
    let mut high = 1.;
    loop {
        let middle = (low + high) * 0.5;
        if middle == low || middle == high {
            return cubic_point(segment, middle)[0];
        }
        if cubic_point(segment, middle)[1] > y { low = middle; } else { high = middle; }
    }
}

#[test]
fn directed_binary_operations_match_independent_dyadic_units() {
    let values = [
        0, 1, 2, 3, 0x007f_ffff, 0x0080_0000, 0x0080_0001,
        0x3300_0000, 0x3eff_ffff, 0x3f00_0000, 0x3f00_0001,
        0x3f7f_ffff, 0x3f80_0000, 0x3f80_0001, 0x7f7f_fffe, 0x7f7f_ffff,
    ];
    for a in values.map(f32::from_bits) {
        for b in values.map(f32::from_bits) {
            for c in values.map(f32::from_bits) {
                let expected = match exact_sum_order(a, b, c) {
                    Ordering::Less => -1, Ordering::Equal => 0, Ordering::Greater => 1,
                };
                assert_eq!(positive_sum_order(a, b, c), expected, "{a:?} + {b:?} : {c:?}");
            }
            let difference = positive_sub_floor(a, b);
            if a <= b {
                assert_eq!(difference, 0.);
            } else {
                assert_ne!(exact_sum_order(difference, b, a), Ordering::Greater);
                if difference != f32::MAX {
                    assert_eq!(exact_sum_order(f32::from_bits(difference.to_bits() + 1), b, a),
                        Ordering::Greater);
                }
            }
            if exact_sum_order(a, b, f32::MAX) != Ordering::Greater {
                let sum = positive_add_floor(a, b);
                assert_ne!(exact_sum_order(a, b, sum), Ordering::Less);
                if sum != f32::MAX {
                    assert_eq!(exact_sum_order(a, b, f32::from_bits(sum.to_bits() + 1)),
                        Ordering::Less);
                }
            }
        }
    }
}

#[test]
fn signed_empty_inner_box_uses_the_exact_negative_half_floor() {
    for bits in [1, 2, 3, 0x007f_ffff, 0x0080_0001, 0x0100_0001] {
        let value = f32::from_bits(bits);
        let expected = -f64::from(value) * 0.5;
        let encoded = -positive_half_ceil(value);
        assert!(f64::from(encoded) <= expected);
        if encoded < 0. {
            let next = -f32::from_bits(encoded.abs().to_bits() - 1);
            assert!(f64::from(next) > expected);
        }
        let insets = continuous_insets(Vec2::ZERO, Vec2::ZERO, Vec2::splat(-value));
        assert_eq!(insets.min_inset, Vec2::splat(positive_half_ceil(value)));
        assert_eq!(insets.max_inset, insets.min_inset);
    }
    let insets = continuous_insets(Vec2::new(8., 10.), Vec2::new(1., -2.), Vec2::new(-4., -6.));
    assert_eq!(insets.min_inset, Vec2::new(7., 6.));
    assert_eq!(insets.max_inset, Vec2::new(5., 10.));
    for (inner, expected) in [
        (Vec2::new(-0., 8.), Vec2::new(4., 0.)),
        (Vec2::new(8., -0.), Vec2::new(0., 4.)),
        (Vec2::splat(-0.), Vec2::splat(4.)),
    ] {
        let insets = continuous_insets(Vec2::splat(8.), Vec2::ZERO, inner);
        assert_eq!(insets.min_inset, expected, "signed zero inner={inner:?}");
        assert_eq!(insets.max_inset, expected);
    }
}

#[test]
fn root_encoding_fits_once_and_round_resolution_is_unchanged() {
    let radii = BorderRadius::px(100., 7., 0., 13.);
    let size = Vec2::new(64., 32.);
    let context = ValContext::default();
    for shape in [CornerShape::Round, CornerShape::ParentContinuousImage] {
        assert_eq!(radii.resolve_for_shape(shape, &context, size), radii.resolve(&context, size));
    }
    let resolved = radii.resolve_for_shape(CornerShape::Continuous, &context, size);
    let reaches = continuous_root_reaches(size, resolved);
    assert!(reaches.top_left.x <= 16. && reaches.top_left.y <= 16.);
    assert_eq!(reaches.bottom_right, Vec2::ZERO);
    for radius in [1_f32, 7.195822238922119, 16. / CONTINUOUS_EXTENT, f32::MAX] {
        for value in [f32::from_bits(radius.to_bits() - 1), radius,
            f32::from_bits(radius.to_bits().saturating_add(1).min(f32::MAX.to_bits()))] {
            let actual = continuous_root_reaches(size, sole(Vec2::splat(value))).top_left.x;
            let exact = (f64::from(CONTINUOUS_EXTENT) * f64::from(value)).min(16.);
            assert!(f64::from(actual) <= exact);
            assert!(f64::from(f32::from_bits(actual.to_bits() + 1)) > exact);
        }
    }
    let witness = continuous_root_reaches(Vec2::splat(100.), sole(Vec2::splat(7.195822238922119)));
    assert_eq!(witness.top_left, Vec2::splat(11.));
}

#[test]
fn shape_only_layout_change_marks_computed_node_with_equal_radii() {
    let mut world = World::new();
    let entity = world.spawn((
        Node::default(),
        ComputedNode { size: Vec2::splat(40.), ..Default::default() },
        ComputedUiRenderTargetInfo::default(),
    )).id();
    let mut schedule = Schedule::default();
    schedule.add_systems(update_border_radius);
    schedule.run(&mut world);
    world.clear_trackers();
    world.entity_mut(entity).get_mut::<Node>().unwrap().corner_shape = CornerShape::Continuous;
    schedule.run(&mut world);
    let computed = world.get::<ComputedNode>(entity).unwrap();
    assert_eq!(computed.corner_shape(), CornerShape::Continuous);
    assert_eq!(computed.border_radius(), ResolvedBorderRadius::ZERO);
    let mut changed = world.query_filtered::<Entity, Changed<ComputedNode>>();
    assert_eq!(changed.iter(&world).collect::<Vec<_>>(), [entity]);
    world.entity_mut(entity).get_mut::<Node>().unwrap().corner_shape = CornerShape::Round;
    schedule.run(&mut world);
    assert_eq!(world.get::<ComputedNode>(entity).unwrap().corner_shape(), CornerShape::Round);
}

#[test]
fn actual_inner_rectangle_and_canonical_pairs_preserve_geometry() {
    let edge = f32::from_bits(0.5_f32.to_bits() - 1);
    let node = ComputedNode {
        size: Vec2::ONE,
        border: BorderRect { min_inset: Vec2::splat(edge), max_inset: Vec2::splat(edge) },
        ..Default::default()
    };
    let (center, size) = continuous_box_metrics(node.padding_box());
    assert_eq!(center, Vec2::ZERO);
    assert_eq!(size, Vec2::splat(2_f32.powi(-24)));
    assert_ne!(size.x, node.size.x - edge - edge);
    let single = sole(Vec2::splat(50.));
    assert_eq!(canonical_continuous_reaches(Vec2::splat(10.), single), single);
    // At the symmetric midpoint the cut is 50 * 0.190693981... < 10.
    assert!(continuous_box_has_interior(Vec2::splat(10.), single));
    let empty = sole(Vec2::splat(60.));
    assert_eq!(canonical_continuous_reaches(Vec2::splat(10.), empty), empty);
    assert!(!continuous_box_has_interior(Vec2::splat(10.), empty));
    let right = f32::from_bits(0.5_f32.to_bits() + 1);
    let canonical = canonical_continuous_reaches(Vec2::ONE, ResolvedBorderRadius {
        top_left: Vec2::splat(0.5), top_right: Vec2::new(right, 0.5),
        ..ResolvedBorderRadius::ZERO
    });
    assert_eq!(canonical.top_left, Vec2::splat(0.5));
    assert_eq!(canonical.top_right, Vec2::splat(0.5));
    assert_eq!(canonical_continuous_reaches(Vec2::ONE, canonical), canonical);
    let derived = inset_continuous_reaches(Vec2::splat(100.), single,
        Vec2::new(-45., -45.), Vec2::splat(10.));
    assert_eq!(derived.top_left, Vec2::splat(50.));
}

#[test]
fn strict_interior_preserves_the_nonempty_rounding_witness() {
    let reach = sole(Vec2::splat(11.));
    let width = 2.0976338386535645_f32;
    assert!(!continuous_box_has_interior(Vec2::splat(f32::from_bits(width.to_bits() - 1)), reach));
    assert!(continuous_box_has_interior(Vec2::splat(width), reach));
    assert!(continuous_box_has_interior(Vec2::splat(f32::from_bits(width.to_bits() + 1)), reach));
    let source_midpoint = (f64::from(0.07491141_f32)
        + 3. * f64::from(0.16906_f32) + 3. * f64::from(0.372824_f32)
        + f64::from(0.631494_f32)) / (8. * f64::from(1.5286648_f32));
    assert!(11. * source_midpoint < f64::from(width));
    assert_eq!((11. * cubic_cut(f64::from(width) / 11.)) as f32, width);
}

#[test]
fn exact_connections_and_neighbors_have_distinct_strict_sides() {
    for scale in [2_f32.powi(-100), 1., 2_f32.powi(100)] {
        let reach = Vec2::splat(1.5286648_f32 * scale);
        for (x, y) in [(0.07491141_f32, 0.631494_f32), (0.631494_f32, 0.07491141_f32)] {
            let point = Vec2::new(x * scale, y * scale);
            assert_eq!(continuous_corner_order(point, reach), Ordering::Equal);
            assert!(!continuous_box_has_interior(point, sole(reach)));
            assert_eq!(continuous_corner_order(Vec2::new(f32::from_bits(point.x.to_bits() - 1), point.y), reach),
                Ordering::Less);
            assert_eq!(continuous_corner_order(Vec2::new(f32::from_bits(point.x.to_bits() + 1), point.y), reach),
                Ordering::Greater);
        }
    }
}

#[test]
fn fixed_integer_contour_agrees_with_independent_cubic_inverse() {
    for y_index in 1..40 {
        let y = y_index as f64 / 40.;
        let cut = cubic_cut(y);
        for ratio in [0.8, 1.2] {
            let x = (cut * ratio).min(0.99);
            let expected = if x > cut { Ordering::Greater } else { Ordering::Less };
            for reach in [Vec2::ONE, Vec2::new(40., 2.), Vec2::new(2., 40.),
                Vec2::new(100., 1.), Vec2::splat(2_f32.powi(-100)),
                Vec2::splat(2_f32.powi(100))] {
                let size = Vec2::new((x * f64::from(reach.x)) as f32, (y * f64::from(reach.y)) as f32);
                assert_eq!(continuous_corner_order(size, reach), expected, "{size:?}, {reach:?}");
            }
        }
    }
}

#[test]
fn extreme_reaches_and_subnormal_endpoints_keep_the_same_definition() {
    let tiny = f32::from_bits(1);
    for reach in [Vec2::splat(f32::MAX), Vec2::splat(f32::MIN_POSITIVE), Vec2::splat(tiny)] {
        assert!(continuous_box_has_interior(Vec2::new(tiny, reach.y), sole(reach)));
        assert!(!continuous_box_has_interior(Vec2::new(0., reach.y), sole(reach)));
        assert!(!continuous_box_has_interior(Vec2::new(reach.x, 0.), sole(reach)));
    }
    assert_eq!(continuous_corner_order(Vec2::splat(tiny), Vec2::splat(f32::MAX)), Ordering::Less);
    assert_eq!(continuous_corner_order(Vec2::splat(f32::MAX * 0.5), Vec2::splat(f32::MAX)), Ordering::Greater);
    assert_eq!(continuous_corner_order(Vec2::splat(f32::MIN_POSITIVE * 0.5),
        Vec2::splat(f32::MIN_POSITIVE)), Ordering::Greater);
}

#[test]
fn computed_hit_consumes_encoded_contour_and_keeps_round_behavior() {
    let mut node = ComputedNode {
        size: Vec2::splat(100.),
        border_radius: sole(Vec2::splat(20.)),
        corner_shape: CornerShape::Continuous,
        ..Default::default()
    };
    let reach = f64::from(continuous_root_reaches(node.size, node.border_radius).top_left.x);
    let y = 0.1_f64;
    let cut = reach * cubic_cut(y / reach);
    let outside = Vec2::new((cut - 0.1) as f32 - 50., y as f32 - 50.);
    let inside = Vec2::new((cut + 0.1) as f32 - 50., y as f32 - 50.);
    assert!(!node.contains_point(UiGlobalTransform::default(), outside));
    assert!(node.contains_point(UiGlobalTransform::default(), inside));
    assert!(!node.contains_point(UiGlobalTransform::default(), Vec2::new(-50., 0.)));
    assert!(!node.contains_point(UiGlobalTransform::default(), Vec2::splat(f32::NAN)));
    node.corner_shape = CornerShape::Round;
    assert!(node.contains_point(UiGlobalTransform::default(), Vec2::ZERO));
    node.corner_shape = CornerShape::ParentContinuousImage;
    assert!(node.contains_point(UiGlobalTransform::default(), Vec2::ZERO));
}
