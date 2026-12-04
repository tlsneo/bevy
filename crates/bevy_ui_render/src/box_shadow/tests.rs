use super::*;
use bevy_color::Color;
use bevy_reflect::{PartialReflect, ReflectMut};
use bevy_render::{sync_world::RenderEntity, MainWorld};
use bevy_sprite::BorderRect;
use bevy_ui::ShadowStyle;

fn node() -> ComputedNode {
    ComputedNode {
        size: Vec2::new(160.0, 120.0),
        border: BorderRect {
            min_inset: Vec2::new(7.0, 13.0),
            max_inset: Vec2::new(19.0, 5.0),
        },
        border_radius: ResolvedBorderRadius {
            top_left: Vec2::new(20.0, 24.0),
            top_right: Vec2::new(26.0, 30.0),
            bottom_right: Vec2::new(40.0, 18.0),
            bottom_left: Vec2::new(12.0, 16.0),
        },
        ..Default::default()
    }
}

fn inset() -> ShadowStyle {
    ShadowStyle {
        color: Color::WHITE,
        x_offset: Val::Px(3.0),
        y_offset: Val::Px(-7.0),
        spread_radius: Val::Px(4.0),
        blur_radius: Val::ZERO,
        inset: true,
    }
}

fn resolve(
    node: &ComputedNode,
    style: &ShadowStyle,
) -> Result<Option<InsetGeometry>, InsetGeometryError> {
    resolve_inset_shadow(
        node,
        style,
        &ComputedUiRenderTargetInfo::default(),
        Affine2::IDENTITY,
    )
}

#[test]
fn ordinary_inset_uses_asymmetric_padding_box_and_four_independent_corners() {
    let actual = resolve(&node(), &inset()).unwrap().unwrap();
    assert_eq!(actual.size, Vec2::new(134.0, 102.0));
    assert_eq!(actual.transform.translation, Vec2::new(-6.0, 4.0));
    assert_eq!(
        actual.radius,
        ResolvedBorderRadius {
            top_left: Vec2::new(13.0, 11.0),
            top_right: Vec2::new(7.0, 17.0),
            bottom_right: Vec2::new(21.0, 13.0),
            bottom_left: Vec2::new(5.0, 11.0),
        }
    );
    let hole = actual.hole.unwrap();
    assert_eq!(hole.center, Vec2::new(3.0, -7.0));
    assert_eq!(hole.size, Vec2::new(126.0, 94.0));
    assert_eq!(
        hole.radius,
        ResolvedBorderRadius {
            top_left: Vec2::new(9.0, 7.0),
            top_right: Vec2::new(3.0, 13.0),
            bottom_right: Vec2::new(17.0, 9.0),
            bottom_left: Vec2::new(1.0, 7.0),
        }
    );
}

#[test]
fn empty_padding_empty_hole_and_coincident_hard_edges_have_distinct_meanings() {
    let mut empty = node();
    empty.border.min_inset.x = 160.0;
    assert!(resolve(&empty, &inset()).unwrap().is_none());
    let same = ShadowStyle {
        x_offset: Val::ZERO,
        y_offset: Val::ZERO,
        spread_radius: Val::ZERO,
        ..inset()
    };
    assert!(resolve(&node(), &same).unwrap().is_none());
    let filled = resolve(
        &node(),
        &ShadowStyle {
            spread_radius: Val::Px(1000.0),
            blur_radius: Val::Px(f32::MAX),
            ..inset()
        },
    )
    .unwrap()
    .unwrap();
    assert!(filled.hole.is_none());
    assert_eq!(filled.size, Vec2::new(134.0, 102.0));
}

#[test]
fn hole_expansion_keeps_padding_bounds_and_square_corners() {
    let mut node = node();
    node.border_radius.top_left = Vec2::ZERO;
    let actual = resolve(
        &node,
        &ShadowStyle {
            spread_radius: Val::Px(-20.0),
            ..inset()
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(actual.size, Vec2::new(134.0, 102.0));
    let hole = actual.hole.unwrap();
    assert_eq!(hole.size, Vec2::new(174.0, 142.0));
    assert_eq!(hole.radius.top_left, Vec2::ZERO);
    assert_eq!(hole.radius.bottom_right, Vec2::new(41.0, 33.0));
}

#[test]
fn positive_blur_normalizes_before_narrowing_large_physical_hole() {
    let actual = resolve(
        &node(),
        &ShadowStyle {
            spread_radius: Val::Px(-f32::MAX),
            x_offset: Val::Px(f32::MAX),
            blur_radius: Val::Px(1e20),
            ..inset()
        },
    )
    .unwrap()
    .unwrap();
    let hole = actual.hole.unwrap();
    assert!(hole.size.is_finite() && hole.center.is_finite());
    assert!(
        (f64::from(hole.size.x) / (2.0 * f64::from(f32::MAX) / f64::from(1e20_f32)) - 1.0).abs()
            < 1e-6
    );
    assert!(hole.radius.top_left.x > 1e18);
    assert_eq!(actual.blur, 1e20_f32);
    let context = ValContext {
        scale_factor: 4.0,
        ..ValContext::default()
    };
    assert_eq!(
        inset_length(Val::Px(f32::MAX), &context, 1.0),
        Ok(4.0 * f64::from(f32::MAX))
    );
}

#[test]
fn tiny_unrepresentable_normalized_hole_is_invalid_not_empty() {
    let mut tiny = node();
    tiny.size = Vec2::splat(0.001);
    tiny.border = BorderRect::ZERO;
    tiny.border_radius = ResolvedBorderRadius::ZERO;
    assert!(resolve(
        &tiny,
        &ShadowStyle {
            spread_radius: Val::ZERO,
            blur_radius: Val::Px(f32::MAX),
            ..inset()
        }
    )
    .is_err());
    assert!(resolve(
        &node(),
        &ShadowStyle {
            blur_radius: Val::Px(f32::NAN),
            ..inset()
        }
    )
    .is_err());
}

fn extraction_fixture(style: ShadowStyle) -> (World, Schedule, Entity) {
    let mut render = World::new();
    render.init_resource::<ExtractedBoxShadows>();
    let render_camera = render.spawn_empty().id();
    let mut main = MainWorld::default();
    let camera = main.spawn(RenderEntity::from(render_camera)).id();
    // Layout and camera propagation are this fixture's boundary.
    // The original shadow extraction is the system under test.
    let mut stack_index = ComputedStackIndex::default();
    let ReflectMut::TupleStruct(fields) = stack_index.reflect_mut() else {
        panic!("stack shape")
    };
    fields.field_mut(0).unwrap().apply(&1_u32);
    let mut target = ComputedUiTargetCamera::default();
    let ReflectMut::Struct(fields) = target.reflect_mut() else {
        panic!("camera shape")
    };
    fields.field_mut("camera").unwrap().apply(&Some(camera));
    let entity = main
        .spawn((
            node(),
            stack_index,
            target,
            ComputedUiRenderTargetInfo::default(),
            UiGlobalTransform::default(),
            InheritedVisibility::VISIBLE,
            BoxShadow(vec![style]),
        ))
        .id();
    render.insert_resource(main);
    let mut schedule = Schedule::default();
    schedule.add_systems(extract_shadows);
    (render, schedule, entity)
}

fn extract(render: &mut World, schedule: &mut Schedule) {
    schedule.run(render);
    render.resource_mut::<MainWorld>().clear_trackers();
}

fn extracted(render: &World, entity: Entity) -> (Entity, &ExtractedBoxShadow) {
    let (_, entries) =
        &render.resource::<ExtractedBoxShadows>().box_shadows[&MainEntity::from(entity)];
    assert_eq!(entries.len(), 1);
    let (entity, shadow) = entries.iter().next().unwrap();
    (*entity, shadow)
}

#[test]
fn original_extraction_preserves_invalid_clipped_inset_and_recovers() {
    let (mut render, mut schedule, main) = extraction_fixture(inset());
    extract(&mut render, &mut schedule);
    let previous = extracted(&render, main).0;
    {
        let mut world = render.resource_mut::<MainWorld>();
        let mut node = *world.get::<ComputedNode>(main).unwrap();
        node.size = Vec2::new(f32::MAX, 80.0);
        node.border = BorderRect::ZERO;
        world.entity_mut(main).insert((
            node,
            UiGlobalTransform::from_scale(Vec2::new(4.0, 1.0)),
            CalculatedClip::FullyClipped,
        ));
    }
    extract(&mut render, &mut schedule);
    let (invalid, shadow) = extracted(&render, main);
    assert!(matches!(shadow.kind, BoxShadowKind::InvalidInset));
    assert_eq!(shadow.clip, Some(CalculatedClip::FullyClipped));
    assert!(render.get_entity(previous).is_err());
    render
        .resource_mut::<MainWorld>()
        .entity_mut(main)
        .insert((node(), UiGlobalTransform::default()));
    extract(&mut render, &mut schedule);
    let (recovered, shadow) = extracted(&render, main);
    assert_ne!(recovered, invalid);
    assert!(render.get_entity(invalid).is_err());
    assert!(matches!(shadow.kind, BoxShadowKind::Inset { .. }));
    render
        .resource_mut::<MainWorld>()
        .entity_mut(main)
        .remove::<BoxShadow>();
    extract(&mut render, &mut schedule);
    assert!(render.get_entity(recovered).is_err());
    assert!(!render
        .resource::<ExtractedBoxShadows>()
        .box_shadows
        .contains_key(&MainEntity::from(main)));
}

#[test]
fn original_extraction_omits_coincident_hard_edge_item_and_preserves_outer() {
    let same = ShadowStyle {
        x_offset: Val::ZERO,
        y_offset: Val::ZERO,
        spread_radius: Val::ZERO,
        ..inset()
    };
    let (mut render, mut schedule, main) = extraction_fixture(same);
    extract(&mut render, &mut schedule);
    assert!(render
        .resource::<ExtractedBoxShadows>()
        .box_shadows
        .get(&MainEntity::from(main))
        .is_none_or(|(_, entries)| entries.is_empty()));
    render
        .resource_mut::<MainWorld>()
        .entity_mut(main)
        .insert(BoxShadow(vec![
            ShadowStyle {
                inset: false,
                ..inset()
            },
            same,
        ]));
    extract(&mut render, &mut schedule);
    let (_, shadow) = extracted(&render, main);
    assert!(matches!(shadow.kind, BoxShadowKind::Outer));
    assert_eq!(shadow.blur_radius, 0.0);
}

#[test]
fn hard_edge_ellipse_failure_is_invalid_even_when_all_hole_coordinates_are_finite() {
    let far = ShadowStyle {
        x_offset: Val::Px(1e30),
        y_offset: Val::Px(1e30),
        ..inset()
    };
    assert!(resolve(&node(), &far).is_err());
    let (mut render, mut schedule, main) = extraction_fixture(far);
    render
        .resource_mut::<MainWorld>()
        .entity_mut(main)
        .insert(CalculatedClip::FullyClipped);
    extract(&mut render, &mut schedule);
    assert!(matches!(
        extracted(&render, main).1.kind,
        BoxShadowKind::InvalidInset
    ));

    // Only the actual left-side corners can be selected for this distant hole.
    // They are square, so its finite straight-edge result remains legal.
    let mut square_left = node();
    square_left.border_radius.top_left = Vec2::ZERO;
    square_left.border_radius.bottom_left = Vec2::ZERO;
    assert!(resolve(
        &square_left,
        &ShadowStyle {
            y_offset: Val::ZERO,
            ..far
        }
    )
    .unwrap()
    .is_some());
}

#[test]
fn expanded_hard_hole_does_not_validate_an_unselected_ellipse() {
    let mut node = node();
    node.size = Vec2::splat(100.0);
    node.border = BorderRect::ZERO;
    node.border_radius = ResolvedBorderRadius {
        top_left: Vec2::splat(20.0),
        top_right: Vec2::splat(20.0),
        bottom_right: Vec2::splat(20.0),
        bottom_left: Vec2::splat(20.0),
    };
    let actual = resolve(
        &node,
        &ShadowStyle {
            x_offset: Val::ZERO,
            y_offset: Val::ZERO,
            spread_radius: Val::Px(-1e20),
            ..inset()
        },
    )
    .unwrap()
    .unwrap();
    let hole = actual.hole.unwrap();
    assert!(!(hole.radius.top_left * hole.radius.top_left).is_finite());
    assert_eq!(
        Vec2::splat(50.0) - 0.5 * hole.size + hole.radius.top_left,
        Vec2::ZERO
    );
}

#[test]
fn subpixel_rounded_aa_is_not_cut_off_by_the_hole_bounding_box() {
    let mut small = node();
    small.border = BorderRect::ZERO;
    small.border_radius = ResolvedBorderRadius {
        top_left: Vec2::splat(0.1),
        top_right: Vec2::splat(0.1),
        bottom_right: Vec2::splat(0.1),
        bottom_left: Vec2::splat(0.1),
    };
    assert!(resolve(
        &small,
        &ShadowStyle {
            x_offset: Val::Px(53.1),
            y_offset: Val::Px(64.45),
            spread_radius: Val::ZERO,
            ..inset()
        }
    )
    .unwrap()
    .is_some());
    // The shared ellipse approximation still covers this point even though
    // its straight box distance is 0.6; native.rs checks the actual pixel.
    let q = Vec2::new(0.7, 0.05);
    let p_r = q / (0.1_f32 * 0.1);
    let derivative = 2.0 * p_r;
    let distance = (q.dot(p_r) - 1.0) / derivative.length();
    assert!(((0.5 - distance) - 0.1562328).abs() < 0.00001);
}

#[cfg(target_os = "macos")]
mod native;
