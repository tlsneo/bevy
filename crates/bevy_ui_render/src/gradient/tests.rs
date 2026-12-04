use super::*;
use bevy_ecs::{schedule::Schedule, world::World};
use bevy_extract::MainWorld;
use bevy_reflect::{PartialReflect, ReflectMut};
use bevy_ui::UiPosition;

mod compositing;
mod native;

const RED: LinearRgba = LinearRgba::new(1.0, 0.0, 0.0, 0.5);
const GREEN: LinearRgba = LinearRgba::new(0.0, 1.0, 0.0, 0.5);
const BLUE: LinearRgba = LinearRgba::new(0.0, 0.0, 1.0, 0.5);

#[test]
fn explicit_radii_keep_representable_results_and_reject_unrepresentable_results() {
    let cases = [
        (Val::Px(25.0), 300.0, 2.0, Some(50.0)),
        (Val::Percent(250.0), 160.0, 2.0, Some(400.0)),
        (
            Val::Percent(1e10),
            1e30,
            1.0,
            Some((1e30_f64 * 1e10 / 100.0) as f32),
        ),
        (
            Val::Px(f32::MIN_POSITIVE),
            100.0,
            1.0,
            Some(f32::MIN_POSITIVE),
        ),
        (
            Val::Px(f32::MIN_POSITIVE / 2.0),
            100.0,
            2.0,
            Some(f32::MIN_POSITIVE),
        ),
        (Val::Px(f32::MIN_POSITIVE / 2.0), 100.0, 1.0, None),
        (Val::Px(f32::MAX), 100.0, 2.0, None),
        (Val::Px(0.0), 100.0, 1.0, None),
        (Val::Px(-1.0), 100.0, 1.0, None),
        (Val::Percent(100.0), f32::MIN_POSITIVE / 2.0, 1.0, None),
        (Val::Px(f32::NAN), 100.0, 1.0, None),
    ];
    for (value, size, scale, expected) in cases {
        let actual = resolve_explicit_radial_radius(value, size, scale);
        match expected {
            Some(expected) => {
                let actual = actual.unwrap();
                assert!(actual.is_normal() && actual > 0.0);
                assert!(
                    (f64::from(actual) - f64::from(expected)).abs()
                        <= f64::from(expected).abs() * 2e-7
                );
            }
            None => assert_eq!(actual, Err(RadialNumericError::Radius)),
        }
    }
}

#[test]
fn normalized_radial_preserves_stop_order_hints_and_independent_axes() {
    let stops = [
        ColorStop {
            color: BLUE.into(),
            point: Val::Percent(100.0),
            hint: 0.75,
        },
        ColorStop {
            color: RED.into(),
            point: Val::Percent(25.0),
            hint: 0.2,
        },
        ColorStop {
            color: GREEN.into(),
            point: Val::Percent(25.0),
            hint: 0.3,
        },
    ];
    let center = Vec2::new(-24.0, 6.0);
    let (geometry, stops) = resolve_normalized_radial(
        center,
        [Val::Percent(125.0), Val::Px(12.5)],
        Vec2::new(160.0, 60.0),
        2.0,
        &stops,
    )
    .unwrap();
    match geometry {
        ResolvedGradient::RadialNormalized {
            center: actual,
            radii,
        } => {
            assert_eq!(actual, center);
            assert_eq!(radii, Vec2::new(200.0, 25.0));
        }
        _ => panic!("expected normalized radial geometry"),
    }
    assert_eq!(
        stops,
        vec![(RED, 0.25, 0.2), (GREEN, 0.25, 0.3), (BLUE, 1.0, 0.75)]
    );
}

#[test]
fn normalized_radial_rejects_nonfinite_center_and_physical_geometry() {
    let stops = [
        ColorStop::new(RED, Val::Percent(0.0)),
        ColorStop::new(BLUE, Val::Percent(100.0)),
    ];
    for (center, size) in [
        (Vec2::new(f32::INFINITY, 0.0), Vec2::splat(100.0)),
        (Vec2::new(0.0, f32::NAN), Vec2::splat(100.0)),
        (Vec2::ZERO, Vec2::new(f32::INFINITY, 100.0)),
    ] {
        assert!(matches!(
            resolve_normalized_radial(center, [Val::Px(10.0); 2], size, 1.0, &stops),
            Err(RadialNumericError::Geometry)
        ));
    }
}

#[test]
fn finite_gradient_position_precision_is_shared_at_zero() {
    for bits in [0, 1, 0x0040_0000, 0x007f_ffff] {
        for sign in [0, 0x8000_0000] {
            assert_eq!(
                normalized_gradient_position(f32::from_bits(bits | sign)).to_bits(),
                0
            );
        }
    }
    for value in [
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0,
        -1.0,
        f32::MAX,
        f32::INFINITY,
    ] {
        assert_eq!(
            normalized_gradient_position(value).to_bits(),
            value.to_bits()
        );
    }
}

#[test]
fn repeated_stop_runs_preserve_endpoint_colors_and_last_left_hint() {
    let mut segments = Vec::new();
    for_each_gradient_segment(
        &[
            (RED, 0.25, 0.2),
            (GREEN, 0.25, 0.3),
            (BLUE, 0.75, 0.4),
            (RED, 0.75, 0.7),
        ],
        |start, end, flags| segments.push((start, end, flags)),
    );
    assert_eq!(
        segments,
        vec![
            ((RED, 0.25, 0.2), (RED, 0.25, 0.2), shader_flags::FILL_START),
            ((GREEN, 0.25, 0.3), (BLUE, 0.75, 0.4), 0),
            ((RED, 0.75, 0.7), (RED, 0.75, 0.7), shader_flags::FILL_END),
        ]
    );
    segments.clear();
    for_each_gradient_segment(
        &[
            (RED, -f32::from_bits(1), 0.2),
            (GREEN, 0.0, 0.3),
            (BLUE, f32::from_bits(1), 0.4),
        ],
        |start, end, flags| segments.push((start, end, flags)),
    );
    assert_eq!(
        segments,
        vec![(
            (RED, 0.0, 0.2),
            (BLUE, 0.0, 0.4),
            shader_flags::FILL_START | shader_flags::FILL_END
        ),]
    );
}

#[test]
fn ordered_stop_patterns_have_one_owner_at_every_boundary() {
    let points = [
        -1.0,
        -f32::from_bits(1),
        0.0,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        0.5,
        1.0,
    ];
    let colors = [RED, GREEN, BLUE, LinearRgba::new(1.0, 1.0, 0.0, 0.5)];
    let mut patterns = 0;
    for a in 0..points.len() {
        for b in a..points.len() {
            for c in b..points.len() {
                for d in c..points.len() {
                    let positions = [points[a], points[b], points[c], points[d]];
                    let stops: Vec<_> = positions
                        .into_iter()
                        .zip(colors)
                        .map(|(p, color)| (color, p, 0.5))
                        .collect();
                    let mut segments = Vec::new();
                    for_each_gradient_segment(&stops, |start, end, flags| {
                        segments.push((start, end, flags))
                    });
                    for distance in [-2.0, -1.0, 0.0, f32::MIN_POSITIVE, 0.5, 1.0, 2.0] {
                        let owned: Vec<_> = segments
                            .iter()
                            .filter(|(start, end, flags)| {
                                if distance < start.1 {
                                    flags & shader_flags::FILL_START != 0
                                } else if distance >= end.1 {
                                    flags & shader_flags::FILL_END != 0
                                } else {
                                    true
                                }
                            })
                            .collect();
                        assert_eq!(
                            owned.len(),
                            1,
                            "positions={positions:?}, distance={distance}"
                        );
                        let (start, end, flags) = owned[0];
                        assert!(start.1 <= end.1);
                        if distance < start.1 {
                            assert_ne!(flags & shader_flags::FILL_START, 0);
                            assert_eq!(start.0, colors[0]);
                        } else if distance >= end.1 {
                            assert_ne!(flags & shader_flags::FILL_END, 0);
                            assert_eq!(end.0, colors[3]);
                        } else if positions
                            .iter()
                            .any(|&point| normalized_gradient_position(point) == distance)
                        {
                            let expected = positions
                                .iter()
                                .rposition(|&point| normalized_gradient_position(point) == distance)
                                .unwrap();
                            assert_eq!(start.0, colors[expected]);
                        }
                    }
                    patterns += 1;
                }
            }
        }
    }
    assert_eq!(patterns, 210);
}

#[test]
fn linear_origin_is_the_minimum_projection_without_angle_indexing() {
    let size = Vec2::new(217.0, 89.0);
    for angle in [
        0.0,
        f32::from_bits(FRAC_PI_2.to_bits() - 1),
        FRAC_PI_2,
        PI,
        3.0 * FRAC_PI_2,
        f32::from_bits(TAU.to_bits() - 1),
        TAU,
        -f32::from_bits(1),
    ] {
        let (origin, direction) = linear_gradient_origin(angle, size);
        let direction = Vec2::from_array(direction);
        let projection = Vec2::from_array(origin).dot(direction);
        for corner in QUAD_VERTEX_POSITIONS {
            assert!(projection <= (corner * size).dot(direction));
        }
        let opposite_projection = -projection;
        assert!(
            (opposite_projection - projection - compute_gradient_line_length(angle, size)).abs()
                < 1e-4
        );
    }
    assert_eq!(conic_start_direction(0.0), [0.0, -1.0]);
    assert_eq!(conic_start_direction(FRAC_PI_2), [1.0, 0.0]);
    assert_eq!(conic_start_direction(PI), [0.0, 1.0]);
    assert_eq!(conic_start_direction(3.0 * FRAC_PI_2), [-1.0, 0.0]);
    assert_eq!(conic_start_direction(TAU), [0.0, -1.0]);
}

fn radial_gradient(radius: f32) -> BackgroundGradient {
    BackgroundGradient::from(RadialGradient {
        color_space: InterpolationColorSpace::LinearRgba,
        position: UiPosition::CENTER,
        shape: RadialGradientShape::Ellipse(Val::Px(radius), Val::Percent(75.0)),
        stops: vec![
            ColorStop::new(RED, Val::Percent(0.0)),
            ColorStop::new(BLUE, Val::Percent(100.0)),
        ],
    })
}

fn extraction_fixture() -> (World, Schedule, Entity) {
    let mut render = World::new();
    render.init_resource::<ExtractedGradients>();
    let render_camera = render.spawn_empty().id();
    let mut main = MainWorld::default();
    let camera = main.spawn(RenderEntity::from(render_camera)).id();

    // Layout and camera propagation are the fixture boundary; extraction is the real system.
    let mut stack_index = ComputedStackIndex::default();
    let ReflectMut::TupleStruct(fields) = stack_index.reflect_mut() else {
        panic!("stack index shape")
    };
    fields.field_mut(0).unwrap().apply(&1_u32);
    let mut target_camera = ComputedUiTargetCamera::default();
    let ReflectMut::Struct(fields) = target_camera.reflect_mut() else {
        panic!("camera shape")
    };
    fields.field_mut("camera").unwrap().apply(&Some(camera));

    let entity = main
        .spawn((
            ComputedNode {
                size: Vec2::new(160.0, 80.0),
                ..Default::default()
            },
            stack_index,
            target_camera,
            ComputedUiRenderTargetInfo::default(),
            UiGlobalTransform::default(),
            InheritedVisibility::VISIBLE,
            radial_gradient(40.0),
        ))
        .id();
    render.insert_resource(main);
    let mut schedule = Schedule::default();
    schedule.add_systems(extract_gradients);
    (render, schedule, entity)
}

fn extract(render: &mut World, schedule: &mut Schedule) {
    schedule.run(render);
    render.resource_mut::<MainWorld>().clear_trackers();
}

fn extracted(render: &World, entity: Entity) -> (Entity, &ExtractedGradient) {
    let (_, entries) = render
        .resource::<ExtractedGradients>()
        .items
        .get(&MainEntity::from(entity))
        .unwrap();
    assert_eq!(entries.len(), 1);
    let (&render_entity, gradient) = entries.iter().next().unwrap();
    (render_entity, gradient)
}

#[test]
fn invalid_radial_replaces_old_output_and_recovers_through_original_extraction() {
    let (mut render, mut schedule, entity) = extraction_fixture();
    extract(&mut render, &mut schedule);
    let (original, gradient) = extracted(&render, entity);
    assert!(matches!(
        gradient.resolved_gradient,
        ResolvedGradient::RadialNormalized { .. }
    ));

    render
        .resource_mut::<MainWorld>()
        .entity_mut(entity)
        .insert(radial_gradient(f32::MIN_POSITIVE / 2.0));
    extract(&mut render, &mut schedule);
    let (failed, gradient) = extracted(&render, entity);
    assert_ne!(failed, original);
    assert!(render.get_entity(original).is_err());
    assert!(matches!(
        gradient.resolved_gradient,
        ResolvedGradient::InvalidRadial(RadialNumericError::Radius)
    ));
    assert!(gradient.stops.is_empty());

    extract(&mut render, &mut schedule);
    assert_eq!(extracted(&render, entity).0, failed);

    render
        .resource_mut::<MainWorld>()
        .entity_mut(entity)
        .insert(radial_gradient(20.0));
    extract(&mut render, &mut schedule);
    let (recovered, gradient) = extracted(&render, entity);
    assert_ne!(recovered, failed);
    assert!(render.get_entity(failed).is_err());
    assert!(
        matches!(gradient.resolved_gradient, ResolvedGradient::RadialNormalized { radii, .. } if radii == Vec2::new(20.0, 60.0))
    );

    render
        .resource_mut::<MainWorld>()
        .entity_mut(entity)
        .get_mut::<ComputedNode>()
        .unwrap()
        .size
        .x = 0.0;
    extract(&mut render, &mut schedule);
    assert!(render.get_entity(recovered).is_err());
    assert!(render
        .resource::<ExtractedGradients>()
        .items
        .get(&MainEntity::from(entity))
        .unwrap()
        .1
        .is_empty());

    render
        .resource_mut::<MainWorld>()
        .entity_mut(entity)
        .get_mut::<ComputedNode>()
        .unwrap()
        .size
        .x = 160.0;
    extract(&mut render, &mut schedule);
    let visible_render_entity = extracted(&render, entity).0;
    render
        .resource_mut::<MainWorld>()
        .entity_mut(entity)
        .insert(InheritedVisibility::HIDDEN);
    extract(&mut render, &mut schedule);
    assert!(render.get_entity(visible_render_entity).is_err());
    assert!(render
        .resource::<ExtractedGradients>()
        .items
        .get(&MainEntity::from(entity))
        .unwrap()
        .1
        .is_empty());

    render
        .resource_mut::<MainWorld>()
        .entity_mut(entity)
        .insert(InheritedVisibility::VISIBLE);
    extract(&mut render, &mut schedule);
    let final_render_entity = extracted(&render, entity).0;
    assert_ne!(final_render_entity, visible_render_entity);
    render
        .resource_mut::<MainWorld>()
        .entity_mut(entity)
        .remove::<BackgroundGradient>();
    extract(&mut render, &mut schedule);
    assert!(!render
        .resource::<ExtractedGradients>()
        .items
        .contains_key(&MainEntity::from(entity)));
    assert!(render.get_entity(final_render_entity).is_err());
}

#[test]
fn resize_and_scale_changes_rebuild_invalid_radial_and_recover() {
    let (mut render, mut schedule, entity) = extraction_fixture();
    render
        .resource_mut::<MainWorld>()
        .entity_mut(entity)
        .insert(radial_gradient(2e38));
    extract(&mut render, &mut schedule);
    let mut previous = extracted(&render, entity).0;
    let camera = render.resource::<ExtractedGradients>().items[&MainEntity::from(entity)].0;

    for (stage, height, scale, valid) in [
        (
            "small nonzero height",
            Some(f32::MIN_POSITIVE / 2.0),
            None,
            false,
        ),
        ("restored height", Some(80.0), None, true),
        ("overflowing scale", None, Some(2.0_f32), false),
        ("restored scale", None, Some(1.0_f32), true),
    ] {
        {
            let mut main = render.resource_mut::<MainWorld>();
            let mut node = main.entity_mut(entity);
            if let Some(height) = height {
                node.get_mut::<ComputedNode>().unwrap().size.y = height;
            }
            if let Some(scale) = scale {
                let mut target = node.get_mut::<ComputedUiRenderTargetInfo>().unwrap();
                let ReflectMut::Struct(fields) = target.reflect_mut() else {
                    panic!("target info shape")
                };
                fields.field_mut("scale_factor").unwrap().apply(&scale);
            }
        }
        extract(&mut render, &mut schedule);
        let (current, gradient) = extracted(&render, entity);
        assert_ne!(current, previous, "{stage}");
        assert!(render.get_entity(previous).is_err(), "{stage}");
        assert_eq!(
            render.resource::<ExtractedGradients>().items[&MainEntity::from(entity)].0,
            camera,
            "{stage}"
        );
        if valid {
            assert!(
                matches!(
                    gradient.resolved_gradient,
                    ResolvedGradient::RadialNormalized { radii, .. }
                        if radii == Vec2::new(2e38, 60.0)
                ),
                "{stage}"
            );
            assert_eq!(gradient.stops.len(), 2, "{stage}");
        } else {
            assert!(
                matches!(
                    gradient.resolved_gradient,
                    ResolvedGradient::InvalidRadial(RadialNumericError::Radius)
                ),
                "{stage}"
            );
            assert!(gradient.stops.is_empty(), "{stage}");
        }
        previous = current;
    }
}

#[test]
fn other_radial_profiles_keep_the_original_unit_and_implicit_stop_resolution() {
    let (mut render, mut schedule, entity) = extraction_fixture();
    for gradient in [
        RadialGradient {
            shape: RadialGradientShape::Circle(Val::Px(40.0)),
            stops: vec![
                ColorStop::new(RED, Val::Percent(0.0)),
                ColorStop::new(BLUE, Val::Percent(100.0)),
            ],
            ..Default::default()
        },
        RadialGradient {
            shape: RadialGradientShape::Ellipse(Val::Px(40.0), Val::Px(20.0)),
            stops: vec![
                ColorStop::new(RED, Val::Px(5.0)),
                ColorStop {
                    color: GREEN.into(),
                    point: Val::Auto,
                    hint: 0.25,
                },
                ColorStop::new(BLUE, Val::Px(25.0)),
            ],
            ..Default::default()
        },
    ] {
        render
            .resource_mut::<MainWorld>()
            .entity_mut(entity)
            .insert(BackgroundGradient::from(gradient));
        extract(&mut render, &mut schedule);
        let (_, gradient) = extracted(&render, entity);
        assert!(matches!(
            gradient.resolved_gradient,
            ResolvedGradient::Radial { .. }
        ));
        if gradient.stops.len() == 3 {
            assert_eq!(
                gradient.stops.iter().map(|stop| stop.1).collect::<Vec<_>>(),
                [5.0, 15.0, 25.0]
            );
            assert_eq!(gradient.stops[1].2, 0.25);
        } else {
            assert_eq!(
                gradient.stops.iter().map(|stop| stop.1).collect::<Vec<_>>(),
                [0.0, 40.0]
            );
        }
    }
}
