use super::*;
use bevy_math::{Mat4, UVec4};

struct QueryFixture {
    world: World,
    phase: RetainedViewEntity,
    view: Entity,
    camera: Entity,
    pair: (Entity, MainEntity),
    draw: DrawFunctionId,
}

fn view(phase: RetainedViewEntity) -> ExtractedView {
    ExtractedView {
        retained_view_entity: phase,
        clip_from_view: Mat4::IDENTITY,
        world_from_view: Default::default(),
        clip_from_world: None,
        target_format: TextureFormat::Rgba8UnormSrgb,
        viewport: UVec4::new(0, 0, 160, 80),
        color_grading: ColorGrading::default(),
        invert_culling: false,
    }
}

fn item(pair: (Entity, MainEntity), draw: DrawFunctionId) -> TransparentUi {
    TransparentUi {
        sort_key: FloatOrd(1.0),
        entity: pair,
        pipeline: CachedRenderPipelineId::INVALID,
        draw_function: draw,
        batch_range: 7..8,
        extra_index: PhaseItemExtraIndex::None,
        indexed: true,
    }
}

impl QueryFixture {
    fn new() -> Self {
        let (mut world, mut schedule, main) = extraction_fixture();
        extract(&mut world, &mut schedule);
        let pair = (extracted(&world, main).0, MainEntity::from(main));
        let camera = world.resource::<ExtractedGradients>().items[&pair.1].0;
        world.init_resource::<GradientMeta>();
        world.init_resource::<DrawFunctions<TransparentUi>>();
        let command = RenderCommandState::<TransparentUi, DrawGradientFns>::new(&mut world);
        let draw = world
            .resource::<DrawFunctions<TransparentUi>>()
            .write()
            .add_with::<DrawGradientFns, _>(command);
        let phase = RetainedViewEntity::new(pair.1, None, 0);
        world
            .entity_mut(camera)
            .insert((UiCameraView(camera), view(phase)));
        let local_phase = RetainedViewEntity::new(pair.1, None, 1);
        let local = world.spawn(view(local_phase)).id();
        let mut phases = ViewSortedRenderPhases::<TransparentUi>::default();
        phases.prepare_for_new_frame(phase);
        phases
            .get_mut(&phase)
            .unwrap()
            .add_transient(item(pair, draw));
        world.insert_resource(phases);
        Self {
            world,
            phase,
            view: local,
            camera,
            pair,
            draw,
        }
    }

    fn begin(&mut self) {
        let mut meta = self.world.remove_resource::<GradientMeta>().unwrap();
        let extracted = self.world.remove_resource::<ExtractedGradients>().unwrap();
        let mut phases = self
            .world
            .remove_resource::<ViewSortedRenderPhases<TransparentUi>>()
            .unwrap();
        begin_gradient_preparation(&mut meta, &extracted, &mut phases, self.draw);
        self.world.insert_resource(meta);
        self.world.insert_resource(extracted);
        self.world.insert_resource(phases);
    }

    fn readiness(&self) -> Result<GradientReadiness, GradientQueryError> {
        let phases = self
            .world
            .resource::<ViewSortedRenderPhases<TransparentUi>>();
        gradient_readiness(
            &self.world,
            self.phase,
            self.view,
            &phases[&self.phase].items[&self.pair],
            self.camera,
        )
    }
}

#[test]
fn geometry_query_uses_registered_tuple_and_actual_extraction() {
    let fixture = QueryFixture::new();
    assert_eq!(gradient_draw_id(&fixture.world), Some(fixture.draw));
    assert!(fixture
        .world
        .resource::<DrawFunctions<TransparentUi>>()
        .read()
        .get_id::<DrawGradient>()
        .is_none());
    let actual = &fixture
        .world
        .resource::<ViewSortedRenderPhases<TransparentUi>>()[&fixture.phase]
        .items[&fixture.pair];
    let geometry = gradient_geometry(&fixture.world, actual, fixture.camera).unwrap();
    assert_eq!(geometry.camera, fixture.camera);
    assert_eq!(geometry.rect.size(), Vec2::new(160.0, 80.0));
    assert_eq!(geometry.transform, Affine2::IDENTITY);
    assert!(geometry.clip.is_none());
    assert!(matches!(
        gradient_geometry(&fixture.world, actual, fixture.view),
        Err(GradientQueryError::Stale)
    ));
    let mut wrong = item(fixture.pair, fixture.draw);
    wrong.entity.1 = MainEntity::from(fixture.view);
    assert!(matches!(
        gradient_geometry(&fixture.world, &wrong, fixture.camera),
        Err(GradientQueryError::Missing)
    ));
}

#[test]
fn preparation_invalidates_every_duplicate_pair_and_recovers_next_pass() {
    let mut fixture = QueryFixture::new();
    for count in [2, 3] {
        {
            let mut phases = fixture
                .world
                .resource_mut::<ViewSortedRenderPhases<TransparentUi>>();
            for index in 1..count {
                let phase = RetainedViewEntity::new(fixture.pair.1, None, index);
                phases.prepare_for_new_frame(phase);
                phases
                    .get_mut(&phase)
                    .unwrap()
                    .add_transient(item(fixture.pair, fixture.draw));
            }
        }
        fixture.begin();
        let meta = fixture.world.resource::<GradientMeta>();
        assert!(matches!(
            meta.prepared[&fixture.pair],
            Err(GradientQueryError::Invalid)
        ));
        let phases = fixture
            .world
            .resource::<ViewSortedRenderPhases<TransparentUi>>();
        assert_eq!(phases.len(), count as usize);
        for phase in phases.values() {
            assert_eq!(phase.items[&fixture.pair].batch_range, 0..0);
        }
        assert_eq!(fixture.readiness(), Err(GradientQueryError::Invalid));
    }
    fixture
        .world
        .resource_mut::<ViewSortedRenderPhases<TransparentUi>>()
        .retain(|phase, _| *phase == fixture.phase);
    fixture.begin();
    assert_eq!(fixture.readiness(), Ok(GradientReadiness::Waiting));
}

#[test]
fn preparation_clears_old_ranges_and_requires_current_output() {
    let mut fixture = QueryFixture::new();
    fixture
        .world
        .entity_mut(fixture.pair.0)
        .insert(GradientBatch { range: 0..3 });
    {
        let mut meta = fixture.world.resource_mut::<GradientMeta>();
        meta.indices.push(0);
        meta.vertices.push(UiGradientVertex::zeroed());
        meta.prepared.insert(
            fixture.pair,
            Ok(PreparedGradient {
                phase: fixture.phase,
                camera: fixture.camera,
                pipeline: CachedRenderPipelineId::INVALID,
                batch_range: 7..8,
                output: PreparedGradientOutput::Ready {
                    indices: 0..3,
                    vertices: 0..3,
                },
            }),
        );
    }
    fixture.begin();
    let meta = fixture.world.resource::<GradientMeta>();
    assert!(meta.indices.is_empty());
    assert!(meta.vertices.is_empty());
    assert!(meta.view_bind_group.is_none());
    assert_eq!(fixture.readiness(), Ok(GradientReadiness::Waiting));
    assert!(fixture.world.get::<GradientBatch>(fixture.pair.0).is_some());
    fixture
        .world
        .resource_mut::<GradientMeta>()
        .prepared
        .clear();
    assert_eq!(fixture.readiness(), Ok(GradientReadiness::Waiting));
}

#[test]
fn readiness_distinguishes_empty_output_from_invalid_geometry_and_stale_views() {
    let mut fixture = QueryFixture::new();
    fixture.begin();
    assert_eq!(fixture.readiness(), Ok(GradientReadiness::Waiting));
    // This is the query's preparation boundary; native tests exercise the producer.
    fixture
        .world
        .resource_mut::<GradientMeta>()
        .prepared
        .get_mut(&fixture.pair)
        .unwrap()
        .as_mut()
        .unwrap()
        .output = PreparedGradientOutput::NoOp;
    assert_eq!(fixture.readiness(), Ok(GradientReadiness::NoOp));
    fixture
        .world
        .get_mut::<ExtractedView>(fixture.view)
        .unwrap()
        .target_format = TextureFormat::Rgba16Float;
    assert_eq!(fixture.readiness(), Err(GradientQueryError::Stale));
    fixture
        .world
        .get_mut::<ExtractedView>(fixture.view)
        .unwrap()
        .target_format = TextureFormat::Rgba8UnormSrgb;
    let original_local = fixture.view;
    fixture.view = fixture.camera;
    assert_eq!(fixture.readiness(), Err(GradientQueryError::Stale));
    fixture.view = original_local;
    fixture
        .world
        .resource_mut::<ExtractedGradients>()
        .items
        .get_mut(&fixture.pair.1)
        .unwrap()
        .1
        .get_mut(&fixture.pair.0)
        .unwrap()
        .resolved_gradient = ResolvedGradient::InvalidRadial(RadialNumericError::Radius);
    assert_eq!(fixture.readiness(), Err(GradientQueryError::Invalid));
}

#[test]
fn clipped_polygon_emits_only_positive_area_fan_triangles() {
    assert!(gradient_triangles([]).unwrap().is_empty());
    assert!(gradient_triangles([Vec2::ZERO, Vec2::X])
        .unwrap()
        .is_empty());
    assert!(
        gradient_triangles([Vec2::ZERO, Vec2::X, Vec2::new(2.0, 0.0)])
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        gradient_triangles([Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]).unwrap(),
        [[0, 1, 2], [0, 2, 3]]
    );
    assert_eq!(
        gradient_triangles([Vec2::ZERO, Vec2::X, Vec2::new(2.0, 0.0), Vec2::ONE]).unwrap(),
        [[0, 2, 3]]
    );
    assert_eq!(
        gradient_triangles([Vec2::ZERO, Vec2::Y, Vec2::ONE, Vec2::X]).unwrap(),
        [[0, 1, 2], [0, 2, 3]]
    );
    assert_eq!(
        gradient_triangles([Vec2::ZERO, Vec2::new(f32::INFINITY, 0.0), Vec2::ONE]),
        Err(GradientQueryError::Invalid)
    );
}
