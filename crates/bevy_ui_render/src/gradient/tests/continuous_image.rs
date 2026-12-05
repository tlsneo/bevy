use super::*;
use crate::continuous_corner_tests::{image_fixture, image_frame, image_item};
use bevy_color::Color;
use bevy_render::render_resource::binding_types::{sampler, texture_2d};

pub(super) fn assert_original_preparation(source: &mut World, shader: Handle<Shader>) {
    let device = source.resource::<RenderDevice>().clone();
    let queue = source.resource::<RenderQueue>().clone();
    let cache = source.remove_resource::<PipelineCache>().unwrap();
    let uniforms = source.remove_resource::<ViewUniforms>().unwrap();
    let (mut render, mut extract_schedule, parent, child) = image_fixture();
    let mut image_assets = Assets::<Image>::default();
    let image_handle = image_assets.add(Image::default());
    let image = ImageNode {
        image: image_handle.clone(),
        image_mode: NodeImageMode::Stretch,
        rect: Some(Rect::new(0.0, 0.0, 0.5, 0.5)),
        ..ImageNode::solid_color(Color::WHITE)
    };
    render
        .resource_mut::<MainWorld>()
        .entity_mut(child)
        .insert(image.clone());
    image_frame(&mut render, &mut extract_schedule);
    let camera = render.resource::<ExtractedUiNodes>().uinodes[&MainEntity::from(child)].0;
    render.insert_resource(device.clone());
    render.insert_resource(queue);
    render.insert_resource(cache);
    render.insert_resource(uniforms);
    render.init_resource::<UiMeta>();
    render.init_resource::<ImageNodeBindGroups>();
    render.init_resource::<SpriteAssetEvents>();
    render.init_resource::<RenderAssets<GpuImage>>();
    render.init_resource::<SpecializedRenderPipelines<UiPipeline>>();
    render.init_resource::<ViewSortedRenderPhases<TransparentUi>>();
    render.init_resource::<DrawFunctions<TransparentUi>>();
    let draw = RenderCommandState::<TransparentUi, DrawUi>::new(&mut render);
    render
        .resource::<DrawFunctions<TransparentUi>>()
        .write()
        .add_with::<DrawUi, _>(draw);
    render.insert_resource(UiPipeline {
        view_layout: BindGroupLayoutDescriptor::new(
            "actual continuous UI view",
            &BindGroupLayoutEntries::single(
                ShaderStages::VERTEX_FRAGMENT,
                uniform_buffer::<ViewUniform>(true),
            ),
        ),
        image_layout: BindGroupLayoutDescriptor::new(
            "actual continuous UI texture",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                ),
            ),
        ),
        shader,
    });
    let descriptor = TextureDescriptor {
        label: Some("continuous private image fixture"),
        size: Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8UnormSrgb,
        usage: TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    };
    let texture = device.create_texture(&descriptor);
    render.resource_mut::<RenderAssets<GpuImage>>().insert(
        image_handle.id(),
        GpuImage {
            texture_view: texture.create_view(&TextureViewDescriptor::default()),
            texture,
            sampler: device.create_sampler(&SamplerDescriptor::default()),
            texture_descriptor: descriptor,
            texture_view_descriptor: None,
            had_data: false,
        },
    );
    let phase = RetainedViewEntity::new(MainEntity::from(child), None, 0);
    render.entity_mut(camera).insert((
        UiCameraView(camera),
        ViewUniformOffset { offset: 0 },
        ExtractedView {
            retained_view_entity: phase,
            clip_from_view: Mat4::IDENTITY,
            world_from_view: Default::default(),
            clip_from_world: None,
            target_format: TextureFormat::Rgba8UnormSrgb,
            viewport: UVec4::new(0, 0, 160, 80),
            color_grading: ColorGrading::default(),
            invert_culling: false,
        },
    ));
    let mut queue_schedule = Schedule::default();
    queue_schedule.add_systems(queue_uinodes);
    let mut prepare = Schedule::default();
    prepare.add_systems(prepare_uinodes);
    let mut cleanup = Schedule::default();
    cleanup.add_systems(clear_batches);

    let mut previous = None;
    for (stage, expected_drawable, expected_invalid) in [
        ("valid", true, false),
        ("invalid-under-empty-clip", false, true),
        ("recovered", true, false),
        ("actual-empty-intersection", false, false),
    ] {
        {
            let mut main = render.resource_mut::<MainWorld>();
            match stage {
                "invalid-under-empty-clip" => {
                    main.entity_mut(child)
                        .remove::<ChildOf>()
                        .insert(CalculatedClip::FullyClipped);
                }
                "recovered" => {
                    main.entity_mut(child)
                        .remove::<CalculatedClip>()
                        .insert(ChildOf(parent));
                }
                "actual-empty-intersection" => {
                    main.entity_mut(child)
                        .insert(UiGlobalTransform::from_xy(400.0, 400.0));
                }
                _ => {}
            }
        }
        image_frame(&mut render, &mut extract_schedule);
        let (entity, item) = image_item(&render, child);
        if let Some(previous) = previous {
            assert_ne!(entity, previous);
            assert!(
                render.get_entity(previous).is_err(),
                "{stage}: old render entity"
            );
        }
        assert_eq!(
            matches!(
                item.item,
                ExtractedUiItem::Node {
                    corner: ExtractedCorner::InvalidParentImage,
                    ..
                }
            ),
            expected_invalid
        );
        render
            .resource_mut::<ViewSortedRenderPhases<TransparentUi>>()
            .prepare_for_new_frame(phase);
        queue_schedule.run(&mut render);
        render.resource_mut::<PipelineCache>().process_queue();
        let original_vertices = if expected_drawable {
            // Preserve the exact original f32 clip interpolation under the same
            // real geometry/texture/clip. World position and local point are
            // separate payloads; inverse-transforming the rounded position is
            // not the original interpolated point.
            let saved_corner = {
                let mut nodes = render.resource_mut::<ExtractedUiNodes>();
                let node = nodes
                    .uinodes
                    .get_mut(&MainEntity::from(child))
                    .unwrap()
                    .1
                    .get_mut(&entity)
                    .unwrap();
                let ExtractedUiItem::Node { corner, .. } = &mut node.item else {
                    panic!("image item")
                };
                mem::replace(corner, ExtractedCorner::Round)
            };
            prepare.run(&mut render);
            let vertices = render.resource::<UiMeta>().vertices.values().clone();
            cleanup.run(&mut render);
            {
                let mut nodes = render.resource_mut::<ExtractedUiNodes>();
                let node = nodes
                    .uinodes
                    .get_mut(&MainEntity::from(child))
                    .unwrap()
                    .1
                    .get_mut(&entity)
                    .unwrap();
                let ExtractedUiItem::Node { corner, .. } = &mut node.item else {
                    panic!("image item")
                };
                *corner = saved_corner;
            }
            Some(vertices)
        } else {
            None
        };
        prepare.run(&mut render);
        let item = &render.resource::<ViewSortedRenderPhases<TransparentUi>>()[&phase].items
            [&(entity, MainEntity::from(child))];
        assert_eq!(!item.batch_range.is_empty(), expected_drawable, "{stage}");
        assert!(render
            .resource::<PipelineCache>()
            .get_render_pipeline(item.pipeline)
            .is_some());
        if expected_invalid {
            assert!(
                render.get::<UiBatch>(entity).is_none(),
                "{stage}: invalid cannot own a carrier"
            );
            assert!(render.resource::<UiMeta>().vertices.is_empty());
            assert!(render.resource::<UiMeta>().indices.is_empty());
        }
        if expected_drawable {
            let vertices = render.resource::<UiMeta>().vertices.values();
            assert_eq!(vertices.len(), 4);
            let originals = original_vertices.as_ref().unwrap();
            assert_eq!(vertices.len(), originals.len());
            for (vertex, original) in vertices.iter().zip(originals) {
                assert_eq!(vertex.size, [70.0, 60.0]);
                assert_eq!(vertex.border, [0.0, 0.0, 70.0, 60.0]);
                assert_ne!(vertex.flags & shader_flags::CONTINUOUS, 0);
                assert_ne!(vertex.flags & shader_flags::TEXTURED, 0);
                assert_eq!(
                    vertex.position.map(f32::to_bits),
                    original.position.map(f32::to_bits)
                );
                assert_eq!(vertex.uv.map(f32::to_bits), original.uv.map(f32::to_bits));
                let expected_point = [original.point[0] + 5.0, original.point[1] + 5.0];
                assert_eq!(
                    vertex.point.map(f32::to_bits),
                    expected_point.map(f32::to_bits)
                );
                println!("continuous image {stage} original_point={:?} actual_point={:?} rounded_world_inverse={:?}",
                    original.point, vertex.point, [vertex.position[0] - 95.0, vertex.position[1] - 95.0]);
            }
        }
        println!("continuous image actual Extract/Queue/Prepare {stage}: pair={:?} range={:?} carrier={}",
            (entity, child), item.batch_range, render.get::<UiBatch>(entity).is_some());
        previous = Some(entity);
        cleanup.run(&mut render);
        assert!(render
            .query_filtered::<Entity, With<UiBatch>>()
            .iter(&render)
            .next()
            .is_none());
    }

    // Three same-texture items: the invalid middle image must break the original
    // carrier, preserving separate real batches on both sides.
    let (before, after) = {
        let mut main = render.resource_mut::<MainWorld>();
        main.entity_mut(child)
            .remove::<ChildOf>()
            .insert(UiGlobalTransform::from_xy(100.0, 100.0));
        let target = *main.get::<ComputedUiTargetCamera>(child).unwrap();
        let mut spawn_guard = |index: u32| {
            let mut stack = ComputedStackIndex::default();
            let ReflectMut::TupleStruct(fields) = stack.reflect_mut() else {
                panic!("stack shape")
            };
            fields.field_mut(0).unwrap().apply(&index);
            main.spawn((
                ComputedNode {
                    size: Vec2::splat(10.0),
                    ..Default::default()
                },
                stack,
                target,
                UiGlobalTransform::default(),
                InheritedVisibility::VISIBLE,
                ImageNode {
                    rect: None,
                    ..image.clone()
                },
            ))
            .id()
        };
        (spawn_guard(0), spawn_guard(2))
    };
    for valid in [false, true] {
        if valid {
            render
                .resource_mut::<MainWorld>()
                .entity_mut(child)
                .insert(ChildOf(parent));
        }
        image_frame(&mut render, &mut extract_schedule);
        let entities = [
            image_item(&render, before).0,
            image_item(&render, child).0,
            image_item(&render, after).0,
        ];
        render
            .resource_mut::<ViewSortedRenderPhases<TransparentUi>>()
            .prepare_for_new_frame(phase);
        queue_schedule.run(&mut render);
        render
            .resource_mut::<ViewSortedRenderPhases<TransparentUi>>()
            .get_mut(&phase)
            .unwrap()
            .sort();
        prepare.run(&mut render);
        let phases = render.resource::<ViewSortedRenderPhases<TransparentUi>>();
        let phase_items = &phases[&phase].items;
        assert_eq!(phase_items.len(), 3);
        assert!(render.get::<UiBatch>(entities[1]).is_none());
        if valid {
            assert_eq!(phase_items[0].batch_range, 0..3);
            assert!(render.get::<UiBatch>(entities[2]).is_none());
            assert_eq!(render.resource::<UiMeta>().indices.len(), 18);
        } else {
            assert_eq!(phase_items[0].batch_range, 0..1);
            assert!(phase_items[1].batch_range.is_empty());
            assert_eq!(phase_items[2].batch_range, 2..3);
            assert!(render.get::<UiBatch>(entities[2]).is_some());
            assert_eq!(render.resource::<UiMeta>().indices.len(), 12);
        }
        println!(
            "continuous image carrier boundary valid={valid}: before={:?} image={:?} after={:?}",
            phase_items[0].batch_range, phase_items[1].batch_range, phase_items[2].batch_range
        );
        cleanup.run(&mut render);
    }
    render
        .resource_mut::<MainWorld>()
        .entity_mut(child)
        .remove::<ImageNode>();
    let removed = image_item(&render, child).0;
    image_frame(&mut render, &mut extract_schedule);
    assert!(render.get_entity(removed).is_err());
    assert!(!render
        .resource::<ExtractedUiNodes>()
        .uinodes
        .contains_key(&MainEntity::from(child)));
}
