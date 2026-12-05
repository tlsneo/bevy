use super::*;
use bevy_color::Color;
use bevy_ecs::{schedule::Schedule, world::World};
use bevy_extract::MainWorld;
use bevy_reflect::{PartialReflect, ReflectMut};

fn sole_top_left(reach: f32) -> ResolvedBorderRadius {
    ResolvedBorderRadius {
        top_left: Vec2::splat(reach),
        ..ResolvedBorderRadius::ZERO
    }
}

#[test]
fn continuous_payload_uses_the_actual_encoded_inner_box() {
    let width = f32::from_bits(0x3eff_ffff);
    let (flags, payload) = continuous_node_payload(
        Vec2::new(1.0, 2.0),
        ResolvedBorderRadius {
            top_left: Vec2::splat(0.5),
            top_right: Vec2::splat(0.5),
            ..ResolvedBorderRadius::ZERO
        },
        BorderRect {
            min_inset: Vec2::new(width, 0.0),
            max_inset: Vec2::new(width, 0.0),
        },
    );
    assert_eq!(payload, [0.0, 0.0, f32::from_bits(0x3380_0000), 2.0]);
    assert_eq!(flags, shader_flags::CONTINUOUS);
    // The old size - left - right order produced a different f32 width.
    assert_ne!((1.0_f32 - width) - width, payload[2]);
}

#[test]
fn continuous_payload_classifies_strict_interior_before_vertex_expansion() {
    let lower = f32::from_bits(2.0976338386535645_f32.to_bits() - 1);
    let equal = 2.0976338386535645_f32;
    let upper = f32::from_bits(equal.to_bits() + 1);
    for (size, empty) in [(lower, true), (equal, false), (upper, false)] {
        let (flags, _) =
            continuous_node_payload(Vec2::splat(size), sole_top_left(11.0), BorderRect::ZERO);
        assert_eq!(flags & shader_flags::EMPTY_OUTER != 0, empty);
        assert_eq!(flags & shader_flags::EMPTY_INNER != 0, empty);
    }
    let (flags, actual) = continuous_node_payload(
        Vec2::splat(100.0),
        sole_top_left(50.0),
        BorderRect {
            min_inset: Vec2::ZERO,
            max_inset: Vec2::splat(92.0),
        },
    );
    assert_eq!(actual, [-46.0, -46.0, 8.0, 8.0]);
    assert_eq!(flags, shader_flags::CONTINUOUS | shader_flags::EMPTY_INNER);
    let (_, signed) = continuous_node_payload(
        Vec2::splat(10.0),
        ResolvedBorderRadius::ZERO,
        BorderRect {
            min_inset: Vec2::new(7.0, 5.0),
            max_inset: Vec2::new(5.0, 9.0),
        },
    );
    assert_eq!(signed, [1.0, -2.0, -2.0, -4.0]);
}

pub(super) fn image_fixture() -> (World, Schedule, Entity, Entity) {
    let mut render = World::new();
    render.init_resource::<ExtractedUiNodes>();
    let render_camera = render.spawn_empty().id();
    let mut main = MainWorld::default();
    #[cfg(feature = "bevy_ui_debug")]
    main.init_resource::<GlobalUiDebugOptions>();
    main.init_resource::<Assets<TextureAtlasLayout>>();
    let camera = main.spawn(RenderEntity::from(render_camera)).id();
    let mut target = ComputedUiTargetCamera::default();
    let ReflectMut::Struct(fields) = target.reflect_mut() else {
        panic!("camera shape")
    };
    fields.field_mut("camera").unwrap().apply(&Some(camera));
    let mut stack = ComputedStackIndex::default();
    let ReflectMut::TupleStruct(fields) = stack.reflect_mut() else {
        panic!("stack shape")
    };
    fields.field_mut(0).unwrap().apply(&1_u32);
    let parent = main
        .spawn((
            ComputedNode {
                size: Vec2::new(100.0, 80.0),
                corner_shape: CornerShape::Continuous,
                border_radius: sole_top_left(20.0),
                padding: BorderRect {
                    min_inset: Vec2::new(10.0, 5.0),
                    max_inset: Vec2::new(20.0, 15.0),
                },
                ..Default::default()
            },
            stack,
            target,
            UiGlobalTransform::from_xy(100.0, 100.0),
            InheritedVisibility::VISIBLE,
        ))
        .id();
    let child = main
        .spawn((
            ComputedNode {
                size: Vec2::new(100.0, 80.0),
                corner_shape: CornerShape::ParentContinuousImage,
                ..Default::default()
            },
            stack,
            target,
            UiGlobalTransform::from_xy(100.0, 100.0),
            InheritedVisibility::VISIBLE,
            ImageNode {
                image_mode: NodeImageMode::Stretch,
                rect: Some(Rect::new(4.0, 8.0, 54.0, 48.0)),
                ..ImageNode::solid_color(Color::WHITE)
            },
            ChildOf(parent),
        ))
        .id();
    render.insert_resource(main);
    let mut schedule = Schedule::default();
    schedule.add_systems((extract_uinode_changes, extract_uinode_images).chain());
    (render, schedule, parent, child)
}

pub(super) fn image_frame(render: &mut World, schedule: &mut Schedule) {
    schedule.run(render);
    render.resource_mut::<MainWorld>().clear_trackers();
}

pub(super) fn image_item(render: &World, entity: Entity) -> (Entity, &ExtractedUiNode) {
    let entries = &render.resource::<ExtractedUiNodes>().uinodes[&MainEntity::from(entity)].1;
    assert_eq!(entries.len(), 1);
    let (render_entity, item) = entries.iter().next().unwrap();
    (*render_entity, item)
}

#[test]
fn continuous_parent_image_rebuilds_from_parent_and_relationship_changes() {
    let (mut render, mut schedule, parent, child) = image_fixture();
    image_frame(&mut render, &mut schedule);
    let (first, item) = image_item(&render, child);
    let ExtractedUiItem::Node {
        corner: ExtractedCorner::ImageContinuous { rect: contour },
        rect,
        atlas_scaling,
        ..
    } = item.item
    else {
        panic!("continuous image")
    };
    assert_eq!(contour, Rect::new(-40.0, -35.0, 30.0, 25.0));
    assert_eq!(rect, Rect::new(8.0, 16.0, 108.0, 96.0));
    assert_eq!(atlas_scaling, Some(Vec2::splat(2.0)));
    let original_transform = item.transform;
    assert!(item.clip.is_some());

    // The child is untouched: only the actual parent's shape changes.
    render
        .resource_mut::<MainWorld>()
        .entity_mut(parent)
        .get_mut::<ComputedNode>()
        .unwrap()
        .corner_shape = CornerShape::Round;
    image_frame(&mut render, &mut schedule);
    let (round, item) = image_item(&render, child);
    assert_ne!(round, first);
    assert!(render.get_entity(first).is_err());
    assert!(matches!(
        item.item,
        ExtractedUiItem::Node {
            corner: ExtractedCorner::Round,
            ..
        }
    ));
    assert_eq!(item.transform, original_transform);
    assert_eq!(item.clip, None);

    render
        .resource_mut::<MainWorld>()
        .entity_mut(parent)
        .get_mut::<ComputedNode>()
        .unwrap()
        .corner_shape = CornerShape::Continuous;
    image_frame(&mut render, &mut schedule);
    let (continuous, _) = image_item(&render, child);
    assert!(render.get_entity(round).is_err());
    render
        .resource_mut::<MainWorld>()
        .entity_mut(child)
        .remove::<ChildOf>();
    image_frame(&mut render, &mut schedule);
    let (invalid, item) = image_item(&render, child);
    assert!(render.get_entity(continuous).is_err());
    assert!(matches!(
        item.item,
        ExtractedUiItem::Node {
            corner: ExtractedCorner::InvalidParentImage,
            ..
        }
    ));
    render
        .resource_mut::<MainWorld>()
        .entity_mut(child)
        .insert(ChildOf(parent));
    image_frame(&mut render, &mut schedule);
    let (recovered, item) = image_item(&render, child);
    assert!(render.get_entity(invalid).is_err());
    assert!(matches!(
        item.item,
        ExtractedUiItem::Node {
            corner: ExtractedCorner::ImageContinuous { .. },
            ..
        }
    ));

    render
        .resource_mut::<MainWorld>()
        .entity_mut(child)
        .insert(UiGlobalTransform::from_xy(400.0, 400.0));
    image_frame(&mut render, &mut schedule);
    let (_, item) = image_item(&render, child);
    assert!(render.get_entity(recovered).is_err());
    assert_eq!(item.clip, Some(CalculatedClip::FullyClipped));
    assert!(
        matches!(item.item, ExtractedUiItem::Node { corner: ExtractedCorner::ImageContinuous { rect }, .. } if rect == Rect::default())
    );

    // A bad parent relation remains an error even under the original empty clip.
    render
        .resource_mut::<MainWorld>()
        .entity_mut(child)
        .insert((
            UiGlobalTransform::from_scale(Vec2::new(2.0, 1.0)),
            CalculatedClip::FullyClipped,
        ));
    image_frame(&mut render, &mut schedule);
    assert!(matches!(
        image_item(&render, child).1.item,
        ExtractedUiItem::Node {
            corner: ExtractedCorner::InvalidParentImage,
            ..
        }
    ));
    let final_entity = image_item(&render, child).0;
    render
        .resource_mut::<MainWorld>()
        .entity_mut(child)
        .remove::<ImageNode>();
    image_frame(&mut render, &mut schedule);
    assert!(render.get_entity(final_entity).is_err());
    assert!(!render
        .resource::<ExtractedUiNodes>()
        .uinodes
        .contains_key(&MainEntity::from(child)));
}

#[test]
fn continuous_parent_image_uses_the_actual_affine_and_distinguishes_degenerate_geometry() {
    let parent = ComputedNode {
        size: Vec2::splat(100.0),
        corner_shape: CornerShape::Continuous,
        border_radius: sole_top_left(20.0),
        ..Default::default()
    };
    let transform =
        Affine2::from_scale_angle_translation(Vec2::new(-2.0, 3.0), 0.7, Vec2::new(30.0, 20.0));
    let parent_transform = UiGlobalTransform::from(transform);
    let image = transform * Affine2::from_translation(Vec2::new(-35.0, -35.0));
    let (rect, reaches) =
        resolve_parent_image_contour(&parent, &parent_transform, image, Vec2::splat(40.0))
            .unwrap()
            .unwrap();
    assert!((rect.min - Vec2::splat(-15.0)).abs().max_element() < 0.00001);
    assert!((rect.max - Vec2::splat(20.0)).abs().max_element() < 0.00001);
    assert!(reaches.top_left.cmpgt(Vec2::ZERO).all());
    let degenerate = UiGlobalTransform::from_scale(Vec2::new(0.0, 1.0));
    assert_eq!(
        resolve_parent_image_contour(&parent, &degenerate, degenerate.affine(), Vec2::splat(20.0)),
        Ok(None)
    );
    let nonrepresentable = UiGlobalTransform::from_scale(Vec2::splat(f32::MIN_POSITIVE));
    assert!(resolve_parent_image_contour(
        &parent,
        &nonrepresentable,
        nonrepresentable.affine(),
        Vec2::splat(20.0)
    )
    .is_err());
}

// Independent test oracle: the source f32 control points are widened to f64.
// The renderer's inverse solver, adaptive step, and strict-side helper are not used.
pub(super) fn oracle_curve(segment: usize, t: f64, reach: [f64; 2]) -> [f64; 2] {
    let k = f64::from(1.5286648273468018_f32);
    let p = [
        [
            [0.0, k],
            [0.0, f64::from(1.0884932_f32)],
            [0.0, f64::from(0.868407_f32)],
            [f64::from(0.07491141_f32), f64::from(0.631494_f32)],
        ],
        [
            [f64::from(0.07491141_f32), f64::from(0.631494_f32)],
            [f64::from(0.16906_f32), f64::from(0.372824_f32)],
            [f64::from(0.372824_f32), f64::from(0.16906_f32)],
            [f64::from(0.631494_f32), f64::from(0.07491141_f32)],
        ],
        [
            [f64::from(0.631494_f32), f64::from(0.07491141_f32)],
            [f64::from(0.868407_f32), 0.0],
            [f64::from(1.0884932_f32), 0.0],
            [k, 0.0],
        ],
    ][segment];
    core::array::from_fn(|axis| {
        let u = 1.0 - t;
        (u * u * u * p[0][axis]
            + 3.0 * u * u * t * p[1][axis]
            + 3.0 * u * t * t * p[2][axis]
            + t * t * t * p[3][axis])
            * (reach[axis] / k)
    })
}

pub(super) fn oracle_cut(depth: f64, reach: [f64; 2]) -> f64 {
    if reach[0] == 0.0 || reach[1] == 0.0 || depth >= reach[1] {
        return 0.0;
    }
    if depth <= 0.0 {
        return reach[0];
    }
    let segment = (0..3)
        .find(|&s| depth >= oracle_curve(s, 1.0, reach)[1])
        .unwrap();
    let (mut lo, mut hi) = (0.0, 1.0);
    // 64 bisections of the independent f64 oracle bound its parameter interval.
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if oracle_curve(segment, mid, reach)[1] > depth {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    oracle_curve(segment, 0.5 * (lo + hi), reach)[0]
}

pub(super) fn oracle_coverage(
    point: [f64; 2],
    size: [f64; 2],
    radii: [[f64; 2]; 4],
    has_interior: bool,
) -> f64 {
    if !has_interior {
        return 0.0;
    }
    let mut distance = (point[0].abs() - 0.5 * size[0]).max(point[1].abs() - 0.5 * size[1]);
    let points = [
        [0.5 * size[0] + point[0], 0.5 * size[1] + point[1]],
        [0.5 * size[0] - point[0], 0.5 * size[1] + point[1]],
        [0.5 * size[0] - point[0], 0.5 * size[1] - point[1]],
        [0.5 * size[0] + point[0], 0.5 * size[1] - point[1]],
    ];
    for (q, r) in points.into_iter().zip(radii) {
        if r[0] == 0.0 || r[1] == 0.0 || q[0] >= r[0] || q[1] >= r[1] {
            continue;
        }
        let mut nearest = f64::INFINITY;
        // 1024 uniform segments per cubic are a separate dense oracle.
        // On the tested E<=50 domain their geometric bound is below 1/65536 px.
        for segment in 0..3 {
            let mut a = oracle_curve(segment, 0.0, r);
            for i in 1..=1024 {
                let b = oracle_curve(segment, f64::from(i) / 1024.0, r);
                let v = [b[0] - a[0], b[1] - a[1]];
                let u = [q[0] - a[0], q[1] - a[1]];
                let denominator = v[0] * v[0] + v[1] * v[1];
                let t = if denominator == 0.0 {
                    0.0
                } else {
                    ((u[0] * v[0] + u[1] * v[1]) / denominator).clamp(0.0, 1.0)
                };
                nearest = nearest.min((u[0] - t * v[0]).hypot(u[1] - t * v[1]));
                a = b;
            }
        }
        if q[0] >= oracle_cut(q[1], r) {
            nearest = -nearest;
        }
        distance = distance.max(nearest);
    }
    (0.5 - distance).clamp(0.0, 1.0)
}
