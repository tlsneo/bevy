use super::*;
use crate::continuous_corner_tests::{oracle_coverage, oracle_cut};

fn continuous_node(padding_size: f32) -> ComputedNode {
    ComputedNode {
        size: Vec2::splat(100.0),
        corner_shape: CornerShape::Continuous,
        // This resolved f32 r reaches the root's exact E=50 limit.
        border_radius: ResolvedBorderRadius {
            top_left: Vec2::splat(32.708282470703125),
            ..ResolvedBorderRadius::ZERO
        },
        border: BorderRect {
            min_inset: Vec2::ZERO,
            max_inset: Vec2::splat(100.0 - padding_size),
        },
        ..Default::default()
    }
}

// Independent cubic row cuts and f64 normal-density integration. The shader's
// inverse, adaptive AA, erf polynomial and EMPTY_HOLE producer are not reused.
fn continuous_integral(point: [f64; 2], size: f64, reach: f64, sigma: f64) -> f64 {
    let q = [point[0] / sigma, point[1] / sigma];
    let half = 0.5 * size / sigma;
    let reach = [reach / sigma; 2];
    let start = (-3.0_f64).max(q[1] - half);
    let end = 3.0_f64.min(q[1] + half);
    if end <= start {
        return 0.0;
    }
    let step = (end - start) / 4.0;
    let mut sum = 0.0;
    for i in 0..4 {
        let z = start + (f64::from(i) + 0.5) * step;
        let row = q[1] - z;
        let left = -half + oracle_cut(row + half, reach);
        let right = half;
        if right > left {
            sum += (cdf(q[0] - left) - cdf(q[0] - right)) * (-0.5 * z * z).exp()
                / (2.0 * core::f64::consts::PI).sqrt()
                * step;
        }
    }
    sum.clamp(0.0, 1.0)
}

pub(super) fn assert_continuous_pixels(f: &mut Fixture) {
    let mut verified_pixels = 0;
    let mut max_error = 0.0_f64;
    for (label, padding, spread, offset, blur, outer, empty_padding, empty_hole) in [
        (
            "continuous-outer",
            100.0_f32,
            0.0_f32,
            [0.0_f32; 2],
            4.0_f32,
            true,
            false,
            false,
        ),
        (
            "continuous-hard",
            100.0,
            6.0,
            [3.0, -4.0],
            0.0,
            false,
            false,
            false,
        ),
        (
            "continuous-blur",
            100.0,
            6.0,
            [3.0, -4.0],
            4.0,
            false,
            false,
            false,
        ),
        (
            "continuous-cross-midline",
            20.0,
            1.0,
            [0.0; 2],
            2.0,
            false,
            false,
            false,
        ),
        (
            "continuous-empty-hole-hard",
            10.0,
            1.0,
            [0.0; 2],
            0.0,
            false,
            false,
            true,
        ),
        (
            "continuous-empty-hole-blur",
            10.0,
            1.0,
            [0.0; 2],
            4.0,
            false,
            false,
            true,
        ),
        (
            "continuous-empty-padding",
            8.0,
            1.0,
            [0.0; 2],
            0.0,
            false,
            true,
            true,
        ),
        (
            "continuous-coincident-noop",
            100.0,
            0.0,
            [0.0; 2],
            0.0,
            false,
            false,
            false,
        ),
    ] {
        f.world
            .resource_mut::<MainWorld>()
            .entity_mut(f.main)
            .remove::<CalculatedClip>()
            .insert((
                continuous_node(padding),
                UiGlobalTransform::from_xy(128.0, 96.0),
                BoxShadow(vec![ShadowStyle {
                    color: Color::WHITE,
                    x_offset: Val::Px(offset[0]),
                    y_offset: Val::Px(offset[1]),
                    spread_radius: Val::Px(spread),
                    blur_radius: Val::Px(blur),
                    inset: !outer,
                }]),
            ));
        let bytes = f.frame(label);
        if label == "continuous-coincident-noop" {
            assert!(
                f.world.resource::<ViewSortedRenderPhases<TransparentUi>>()[&f.phase]
                    .items
                    .is_empty()
            );
            assert!(f.world.resource::<BoxShadowMeta>().vertices.is_empty());
            assert!(bytes.iter().all(|b| *b == 0));
            continue;
        }
        let shadow = extracted(&f.world, f.main).1;
        assert_eq!(shadow.corner, ExtractedCorner::Continuous);
        assert_eq!(shadow.radius.top_left, Vec2::splat(50.0));
        if !outer {
            let BoxShadowKind::Inset { hole: Some(hole) } = shadow.kind else {
                panic!("{label}: retain actual positive H")
            };
            assert!(hole.size.cmpgt(Vec2::ZERO).all(), "{label}");
            assert_eq!(hole.radius.bottom_right, Vec2::ZERO);
            let sigma = if blur == 0.0 { 1.0 } else { blur };
            assert_eq!(hole.size, Vec2::splat((padding - 2.0 * spread) / sigma));
            assert_eq!(hole.radius.top_left, Vec2::splat((50.0 - spread) / sigma));
        }
        let vertices = f.world.resource::<BoxShadowMeta>().vertices.values();
        assert!(
            !vertices.is_empty(),
            "{label}: original Prepare submits the real item"
        );
        for vertex in vertices {
            assert_ne!(vertex.flags & shader_flags::CONTINUOUS, 0);
            assert_eq!(vertex.flags & shader_flags::EMPTY_OUTER != 0, empty_padding);
            assert_eq!(vertex.flags & 2 != 0, empty_hole);
            if empty_hole {
                assert!(
                    vertex.hole_center_size[2] > 0.0 && vertex.hole_center_size[3] > 0.0,
                    "{label}: do not fake empty by erasing H metrics"
                );
            }
        }

        let points: Vec<(u32, u32)> = if padding <= 20.0 {
            // The top-left padding box occupies [78,78+P] x [46,46+P].
            (0..padding as u32)
                .step_by(2)
                .flat_map(|y| {
                    (0..padding as u32)
                        .step_by(2)
                        .map(move |x| (78 + x, 46 + y))
                })
                .chain([(87, 55)])
                .collect()
        } else {
            vec![
                (76, 46),
                (78, 48),
                (82, 50),
                (85, 53),
                (87, 55),
                (89, 57),
                (93, 61),
                (100, 50),
                (100, 60),
                (78, 96),
                (79, 96),
                (82, 96),
                (88, 96),
                (128, 46),
                (128, 48),
                (128, 52),
                (128, 60),
                (128, 96),
                (172, 96),
                (177, 96),
                (180, 96),
                (128, 145),
                (128, 148),
                (250, 180),
            ]
        };
        let padding_center = (f64::from(padding) - 100.0) * 0.5;
        for (x, y) in points {
            let world_point = [f64::from(x) + 0.5 - 128.0, f64::from(y) + 0.5 - 96.0];
            let actual = f64::from(bytes[((y * WIDTH + x) * 4 + 3) as usize]) / 255.0;
            let expected = if outer {
                continuous_integral(world_point, 100.0, 50.0, f64::from(blur))
            } else {
                let point = [
                    world_point[0] - padding_center,
                    world_point[1] - padding_center,
                ];
                if point
                    .into_iter()
                    .any(|v| v.abs() >= 0.5 * f64::from(padding))
                {
                    0.0
                } else {
                    let cp = oracle_coverage(
                        point,
                        [f64::from(padding); 2],
                        [[50.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]],
                        !empty_padding,
                    );
                    if empty_hole {
                        cp
                    } else {
                        let h = [
                            point[0] - f64::from(offset[0]),
                            point[1] - f64::from(offset[1]),
                        ];
                        let hole_size = f64::from(padding - 2.0 * spread);
                        let hole_reach = f64::from(50.0 - spread);
                        if blur == 0.0 {
                            let ch = oracle_coverage(
                                h,
                                [hole_size; 2],
                                [[hole_reach; 2], [0.0; 2], [0.0; 2], [0.0; 2]],
                                true,
                            );
                            (cp - cp.min(ch)).max(0.0)
                        } else {
                            cp * (1.0
                                - continuous_integral(h, hole_size, hole_reach, f64::from(blur)))
                        }
                    }
                }
            };
            let error = (actual - expected).abs();
            max_error = max_error.max(error);
            verified_pixels += 1;
            println!("continuous-inset-pixel stage={label} point=({x},{y}) actual={actual:.8} cubic_oracle={expected:.8} error={error:.8}");
            assert!(
                error <= 3.0 / 255.0,
                "{label} ({x},{y}): actual default-four-sample pixels"
            );
        }
        if empty_padding {
            assert!(bytes.iter().all(|b| *b == 0));
        }
    }
    // The original InvalidInset identity and zero range survive an empty clip
    // for the continuous branch too, and the next actual extraction recovers.
    f.world
        .resource_mut::<MainWorld>()
        .entity_mut(f.main)
        .insert((
            continuous_node(100.0),
            BoxShadow(vec![ShadowStyle {
                x_offset: Val::Px(f32::NAN),
                ..inset()
            }]),
            CalculatedClip::FullyClipped,
        ));
    let bytes = f.frame("continuous-invalid-fully-clipped");
    let (invalid, shadow) = extracted(&f.world, f.main);
    assert!(matches!(shadow.kind, BoxShadowKind::InvalidInset));
    assert!(f.world.resource::<BoxShadowMeta>().vertices.is_empty());
    assert!(
        f.world.resource::<ViewSortedRenderPhases<TransparentUi>>()[&f.phase]
            .items
            .values()
            .all(|i| i.batch_range.is_empty())
    );
    assert!(bytes.iter().all(|b| *b == 0));
    f.world
        .resource_mut::<MainWorld>()
        .entity_mut(f.main)
        .remove::<CalculatedClip>()
        .insert(BoxShadow(vec![inset()]));
    let bytes = f.frame("continuous-recovered");
    assert!(f.world.get_entity(invalid).is_err());
    assert!(matches!(
        extracted(&f.world, f.main).1.kind,
        BoxShadowKind::Inset { .. }
    ));
    assert!(bytes.iter().any(|b| *b != 0));
    println!(
        "continuous native shadow verified_pixels={verified_pixels} maximum_error={max_error:.9}"
    );
}
