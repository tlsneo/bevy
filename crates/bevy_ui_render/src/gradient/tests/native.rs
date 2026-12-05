use super::*;

#[path = "continuous.rs"]
mod continuous;
#[path = "continuous_image.rs"]
mod continuous_image;
use bevy_app::TaskPoolPlugin;
use bevy_asset::AssetPlugin;
use bevy_image::ImagePlugin;
use bevy_math::{Mat4, UVec4, Vec3, Vec4};
use bevy_mesh::MeshPlugin;
use bevy_render::{renderer::RenderAdapterInfo, RenderPlugin};
use std::{sync::mpsc, time::Duration};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NumericInput {
    operation_flags: [u32; 4],
    point_center: [f32; 4],
    direction_range: [f32; 4],
    start_color: [f32; 4],
    end_color: [f32; 4],
    hint_distance: [f32; 4],
}

impl NumericInput {
    fn constant_color() -> Self {
        Self {
            operation_flags: [3, shader_flags::FILL_START | shader_flags::FILL_END, 0, 0],
            point_center: [0.0; 4],
            direction_range: [1.0, 1.0, 0.0, 1.0],
            start_color: BLUE.to_f32_array(),
            end_color: BLUE.to_f32_array(),
            hint_distance: [0.5, 0.0, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct NumericOutput {
    distance: [f32; 4],
    color: [f32; 4],
}

struct NumericCase {
    label: String,
    input: NumericInput,
    expected_distance: f64,
    expected_color: Option<[f32; 4]>,
}

fn numeric_cases() -> (Vec<NumericCase>, Vec<(Range<usize>, [f32; 4])>) {
    let mut cases = Vec::new();
    let division_limit = f32::from_bits(0x7e80_0000);
    let below_limit = f32::from_bits(division_limit.to_bits() - 1);
    let above_limit = f32::from_bits(division_limit.to_bits() + 1);
    let four_minimum = f32::from_bits(0x0180_0000);
    for (label, point, radii) in [
        (
            "two_subnormal_quotients_normal_distance",
            [1.0, 1.0],
            [1e38, 1e38],
        ),
        ("single_subnormal_distance", [1.0, 0.0], [1e38, 1e38]),
        ("mixed_subnormal_normal_quotients", [1.0, 2.0], [1e38, 1e38]),
        ("ordinary_ellipse", [35.0, 25.0], [100.0, 40.0]),
        ("different_axis_magnitudes", [5e-31, 5e29], [1e-30, 1e30]),
        ("outside_ellipse_axes", [101.0, 0.0], [100.0, 40.0]),
        ("center", [0.0, 0.0], [100.0, 40.0]),
        ("below_division_limit_tiny", [1.0, 1.0], [below_limit; 2]),
        ("exact_division_limit_tiny", [1.0, 1.0], [division_limit; 2]),
        ("above_division_limit_tiny", [1.0, 1.0], [above_limit; 2]),
        (
            "below_division_limit_ordinary",
            [below_limit / 2.0; 2],
            [below_limit; 2],
        ),
        (
            "exact_division_limit_ordinary",
            [division_limit / 2.0; 2],
            [division_limit; 2],
        ),
        (
            "above_division_limit_ordinary",
            [above_limit / 2.0; 2],
            [above_limit; 2],
        ),
        (
            "maximum_radius_ordinary",
            [f32::MAX / 2.0; 2],
            [f32::MAX; 2],
        ),
        ("maximum_radius_tiny", [4.0, 4.0], [f32::MAX; 2]),
        (
            "below_minimum_scaled_numerator_mixed",
            [
                f32::from_bits(four_minimum.to_bits() - 1),
                f32::MIN_POSITIVE,
            ],
            [1e38, 1.0],
        ),
        (
            "exact_minimum_scaled_numerator_mixed",
            [four_minimum, f32::MIN_POSITIVE],
            [1e38, 1.0],
        ),
        (
            "above_minimum_scaled_numerator_mixed",
            [
                f32::from_bits(four_minimum.to_bits() + 1),
                f32::MIN_POSITIVE,
            ],
            [1e38, 1.0],
        ),
    ] {
        let mut input = NumericInput::constant_color();
        input.operation_flags[0] = 0;
        input.point_center[..2].copy_from_slice(&point);
        input.direction_range[..2].copy_from_slice(&radii);
        let distance = if point[0].abs() > radii[0] || point[1].abs() > radii[1] {
            2.0
        } else {
            (f64::from(point[0]) / f64::from(radii[0]))
                .hypot(f64::from(point[1]) / f64::from(radii[1]))
        };
        let expected_distance = if (distance as f32) < f32::MIN_POSITIVE {
            0.0
        } else {
            distance
        };
        cases.push(NumericCase {
            label: label.into(),
            input,
            expected_distance,
            expected_color: Some(BLUE.to_f32_array()),
        });
    }
    let mut threshold = cases[0].input;
    threshold.direction_range[2] = 1.3e-38;
    threshold.direction_range[3] = 1.3e-38;
    threshold.start_color = RED.to_f32_array();
    cases.push(NumericCase {
        label: "normal_radial_distance_crosses_tiny_hard_stop".into(),
        input: threshold,
        expected_distance: cases[0].expected_distance,
        expected_color: Some(BLUE.to_f32_array()),
    });

    let axes = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
    for (start_index, start) in [0.0, FRAC_PI_2, PI, 3.0 * FRAC_PI_2]
        .into_iter()
        .enumerate()
    {
        for (point_index, point) in axes.into_iter().enumerate() {
            let mut input = NumericInput::constant_color();
            input.operation_flags[0] = 1;
            input.point_center[..2].copy_from_slice(&point);
            input.direction_range[..2].copy_from_slice(&conic_start_direction(start));
            cases.push(NumericCase {
                label: format!("conic_start_{start_index}_axis_{point_index}"),
                input,
                expected_distance: ((point_index + 4 - start_index) % 4) as f64
                    * core::f64::consts::FRAC_PI_2,
                expected_color: Some(BLUE.to_f32_array()),
            });
        }
    }
    for (label, point, distance) in [
        ("conic_center", [0.0, 0.0], 0.0),
        ("conic_positive_seam", [1e-8, -1.0], 1e-8),
        (
            "conic_negative_seam",
            [-1e-8, -1.0],
            f64::from(f32::from_bits(TAU.to_bits() - 1)),
        ),
    ] {
        let mut input = NumericInput::constant_color();
        input.operation_flags[0] = 1;
        input.point_center[..2].copy_from_slice(&point);
        input.direction_range[..2].copy_from_slice(&[0.0, -1.0]);
        cases.push(NumericCase {
            label: label.into(),
            input,
            expected_distance: distance,
            expected_color: Some(BLUE.to_f32_array()),
        });
    }

    let minimum = f32::MIN_POSITIVE;
    let adjacent = f32::from_bits(minimum.to_bits() + 1);
    let wider_end = f32::from_bits(minimum.to_bits() + 8);
    let middle = f32::from_bits(minimum.to_bits() + 4);
    for (label, start, end, distance, hint, color) in [
        (
            "adjacent_normal_start",
            minimum,
            adjacent,
            minimum,
            0.5,
            RED.to_f32_array(),
        ),
        (
            "adjacent_normal_end",
            minimum,
            adjacent,
            adjacent,
            0.5,
            BLUE.to_f32_array(),
        ),
        (
            "tiny_interval_midpoint",
            minimum,
            wider_end,
            middle,
            0.5,
            [0.5, 0.0, 0.5, 0.5],
        ),
        (
            "nondefault_hint",
            0.0,
            1.0,
            0.25,
            0.25,
            [0.5, 0.0, 0.5, 0.5],
        ),
    ] {
        let mut input = NumericInput::constant_color();
        input.start_color = RED.to_f32_array();
        input.direction_range[2] = start;
        input.direction_range[3] = end;
        input.hint_distance = [hint, distance, 0.0, 0.0];
        cases.push(NumericCase {
            label: label.into(),
            input,
            expected_distance: f64::from(distance),
            expected_color: Some(color),
        });
    }

    let mut coverage_groups = Vec::new();
    for operation in [0, 1, 2] {
        let begin = cases.len();
        for_each_gradient_segment(
            &[
                (RED, 0.0, 0.5),
                (GREEN, f32::from_bits(1), 0.5),
                (BLUE, 1.0, 0.5),
            ],
            |start, end, flags| {
                let mut input = NumericInput::constant_color();
                input.operation_flags = [operation, flags, 0, 0];
                if operation == 1 {
                    input.point_center[1] = -1.0;
                    input.direction_range[..2].copy_from_slice(&[0.0, -1.0]);
                }
                input.direction_range[2] = start.1;
                input.direction_range[3] = end.1;
                input.start_color = start.0.to_f32_array();
                input.end_color = end.0.to_f32_array();
                input.hint_distance[0] = start.2;
                cases.push(NumericCase {
                    label: format!(
                        "subnormal_stops_geometry_{operation}_segment_{}",
                        cases.len() - begin
                    ),
                    input,
                    expected_distance: 0.0,
                    expected_color: None,
                });
            },
        );
        coverage_groups.push((begin..cases.len(), GREEN.to_f32_array()));
    }
    for (label, stops, distance, expected) in [
        (
            "shared_stop",
            vec![(RED, 0.0, 0.5), (GREEN, 0.5, 0.5), (BLUE, 1.0, 0.5)],
            0.5,
            GREEN,
        ),
        (
            "first_repeated_before",
            vec![(RED, 0.25, 0.5), (GREEN, 0.25, 0.5), (BLUE, 1.0, 0.5)],
            0.0,
            RED,
        ),
        (
            "first_repeated_at",
            vec![(RED, 0.25, 0.5), (GREEN, 0.25, 0.5), (BLUE, 1.0, 0.5)],
            0.25,
            GREEN,
        ),
        (
            "last_repeated_at",
            vec![(RED, 0.0, 0.5), (GREEN, 0.75, 0.5), (BLUE, 0.75, 0.5)],
            0.75,
            BLUE,
        ),
        (
            "coincident_before",
            vec![(RED, 0.5, 0.5), (GREEN, 0.5, 0.5), (BLUE, 0.5, 0.5)],
            0.0,
            RED,
        ),
        (
            "coincident_at",
            vec![(RED, 0.5, 0.5), (GREEN, 0.5, 0.5), (BLUE, 0.5, 0.5)],
            0.5,
            BLUE,
        ),
    ] {
        let begin = cases.len();
        for_each_gradient_segment(&stops, |start, end, flags| {
            let mut input = NumericInput::constant_color();
            input.operation_flags[1] = flags;
            input.direction_range[2] = start.1;
            input.direction_range[3] = end.1;
            input.start_color = start.0.to_f32_array();
            input.end_color = end.0.to_f32_array();
            input.hint_distance = [start.2, distance, 0.0, 0.0];
            cases.push(NumericCase {
                label: format!("{label}_segment_{}", cases.len() - begin),
                input,
                expected_distance: f64::from(distance),
                expected_color: None,
            });
        });
        coverage_groups.push((begin..cases.len(), expected.to_f32_array()));
    }
    (cases, coverage_groups)
}

fn shader_assets() -> (
    Assets<Shader>,
    Handle<Shader>,
    Handle<Shader>,
    Handle<Shader>,
) {
    let mut shaders = Assets::default();
    let mut ui = None;
    for (path, source) in [
        (
            "embedded://bevy_render/view.wesl",
            include_str!("../../../../bevy_render/src/view.wesl"),
        ),
        (
            "embedded://bevy_render/maths.wesl",
            include_str!("../../../../bevy_render/src/maths.wesl"),
        ),
        (
            "embedded://bevy_render/color_operations.wesl",
            include_str!("../../../../bevy_render/src/color_operations.wesl"),
        ),
        (
            "embedded://bevy_ui_render/corner_shape.wesl",
            include_str!("../../corner_shape.wesl"),
        ),
        (
            "embedded://bevy_ui_render/ui.wesl",
            include_str!("../../ui.wesl"),
        ),
    ] {
        let handle = shaders.add(Shader::from_wesl(source, path));
        if path == "embedded://bevy_ui_render/ui.wesl" {
            ui = Some(handle);
        }
    }
    let gradient = shaders.add(Shader::from_wesl(
        include_str!("../../gradient.wesl"),
        "embedded://bevy_ui_render/gradient.wesl",
    ));
    let numeric = shaders.add(Shader::from_wesl(
        include_str!("numeric.wesl"),
        "embedded://bevy_ui_render/gradient/tests/numeric.wesl",
    ));
    (shaders, gradient, numeric, ui.unwrap())
}

fn read_numeric_results(
    device: &RenderDevice,
    queue: &RenderQueue,
    cache: &mut PipelineCache,
    shader: Handle<Shader>,
    inputs: &[NumericInput],
) -> Vec<NumericOutput> {
    let layout = BindGroupLayoutDescriptor::new(
        "gradient numeric inputs and outputs",
        &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    );
    let pipeline = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("actual gradient WESL numeric fixture".into()),
        layout: vec![layout.clone()],
        shader,
        shader_defs: vec!["IN_LINEAR_RGB".into(), "ANTI_ALIAS".into()],
        entry_point: Some("main".into()),
        zero_initialize_workgroup_memory: true,
        ..Default::default()
    });
    cache.process_queue();
    assert!(
        cache.get_compute_pipeline(pipeline).is_some(),
        "{:?}",
        cache.get_compute_pipeline_state(pipeline)
    );
    let input = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("gradient numeric input"),
        contents: bytemuck::cast_slice(inputs),
        usage: BufferUsages::STORAGE,
    });
    let byte_size = (inputs.len() * size_of::<NumericOutput>()) as u64;
    let output = device.create_buffer(&BufferDescriptor {
        label: Some("gradient numeric output"),
        size: byte_size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&BufferDescriptor {
        label: Some("gradient numeric readback"),
        size: byte_size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let binding = device.create_bind_group(
        "gradient numeric bindings",
        &cache.get_bind_group_layout(&layout),
        &[
            BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    );
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("gradient numeric dispatch"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("gradient numeric dispatch"),
            timestamp_writes: None,
        });
        pass.set_pipeline(cache.get_compute_pipeline(pipeline).unwrap());
        pass.set_bind_group(0, &binding, &[]);
        pass.dispatch_workgroups(inputs.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, byte_size);
    queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
    let (send, receive) = mpsc::channel();
    slice.map_async(MapMode::Read, move |result| send.send(result).unwrap());
    device
        .poll(PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(10)),
        })
        .unwrap();
    receive
        .recv_timeout(Duration::from_secs(1))
        .unwrap()
        .unwrap();
    let bytes = slice.get_mapped_range().unwrap();
    let results = bytemuck::cast_slice::<u8, NumericOutput>(&bytes).to_vec();
    drop(bytes);
    readback.unmap();
    results
}

fn assert_color(actual: [f32; 4], expected: [f32; 4], label: &str) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 2e-6,
            "{label}: color actual={actual}, expected={expected}"
        );
    }
}

#[test]
#[ignore = "requires a native GPU"]
fn native_gradient_numeric_boundaries() {
    let mut app = App::new();
    app.add_plugins((
        TaskPoolPlugin::default(),
        AssetPlugin::default(),
        ImagePlugin::default(),
        MeshPlugin,
        RenderPlugin {
            synchronous_pipeline_compilation: true,
            ..Default::default()
        },
    ));
    app.finish();
    app.cleanup();
    let device = app.world().resource::<RenderDevice>().clone();
    let queue = app.world().resource::<RenderQueue>().clone();
    let adapter = app.world().resource::<RenderAdapterInfo>();
    println!("gradient numeric device: {:?}", &**adapter);
    let mut cache = app
        .sub_app_mut(RenderApp)
        .world_mut()
        .remove_resource::<PipelineCache>()
        .unwrap();
    let (shaders, gradient_shader, numeric_shader, ui_shader) = shader_assets();
    for (id, shader) in shaders.iter() {
        cache.set_shader(id, shader.clone());
    }
    let (cases, coverage_groups) = numeric_cases();
    let inputs: Vec<_> = cases.iter().map(|case| case.input).collect();
    let results =
        read_numeric_results(&device, &queue, &mut cache, numeric_shader.clone(), &inputs);
    assert_eq!(results.len(), cases.len());
    for (case, result) in cases.iter().zip(&results) {
        println!(
            "{} point_center={:?} direction_range={:?} distance={:.9e} color={:?}",
            case.label,
            case.input.point_center,
            case.input.direction_range,
            result.distance[0],
            result.color
        );
    }
    continuous::assert_continuous_numeric(&device, &queue, &mut cache, numeric_shader);
    assert_invalid_radial_is_not_prepared(device, queue, cache, gradient_shader, ui_shader);
    for (case, result) in cases.iter().zip(&results) {
        let actual = f64::from(result.distance[0]);
        let expected = case.expected_distance;
        assert!(actual.is_finite(), "{}: nonfinite distance", case.label);
        if expected == 0.0 {
            assert_eq!(
                actual, 0.0,
                "{}: final subnormal or center must be zero",
                case.label
            );
        } else {
            let tolerance = (expected.abs() * 3e-6).max(f64::from(f32::from_bits(1)) * 4.0);
            assert!(
                (actual - expected).abs() <= tolerance,
                "{}: distance actual={actual:e}, expected={expected:e}",
                case.label
            );
            assert!(
                result.distance[0].is_normal(),
                "{}: representable normal distance was lost",
                case.label
            );
        }
        if case.input.operation_flags[0] == 1 {
            assert!(
                result.distance[0] >= 0.0 && result.distance[0] < TAU,
                "{}: seam wrapped to TAU",
                case.label
            );
        }
        if let Some(expected) = case.expected_color {
            assert_color(result.color, expected, &case.label);
        }
    }
    for (range, expected) in &coverage_groups {
        let results = &results[range.clone()];
        assert_eq!(
            results
                .iter()
                .filter(|result| result.color[3] != 0.0)
                .count(),
            1,
            "coverage {range:?}"
        );
        let mut sum = [0.0; 4];
        for result in results {
            for (sum, value) in sum.iter_mut().zip(result.color) {
                *sum += value;
            }
        }
        assert_color(sum, *expected, &format!("coverage {range:?}"));
    }
    println!("{} actual WESL cases and {} single-contribution groups passed; extraction/queue/prepare invalid recovery passed", cases.len(), coverage_groups.len());
}

fn assert_invalid_radial_is_not_prepared(
    device: RenderDevice,
    queue: RenderQueue,
    cache: PipelineCache,
    shader: Handle<Shader>,
    ui_shader: Handle<Shader>,
) {
    let (mut render, mut extract_schedule, entity) = extraction_fixture();
    render.insert_resource(device.clone());
    render.insert_resource(queue.clone());
    render.insert_resource(cache);
    render.init_resource::<GradientMeta>();
    render.init_resource::<SpecializedRenderPipelines<GradientPipeline>>();
    render.init_resource::<ViewSortedRenderPhases<TransparentUi>>();
    render.init_resource::<DrawFunctions<TransparentUi>>();
    let draw = RenderCommandState::<TransparentUi, DrawGradientFns>::new(&mut render);
    render
        .resource::<DrawFunctions<TransparentUi>>()
        .write()
        .add_with::<DrawGradientFns, _>(draw);
    let view_layout = BindGroupLayoutDescriptor::new(
        "gradient_view_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::VERTEX_FRAGMENT,
            uniform_buffer::<ViewUniform>(true),
        ),
    );
    render.insert_resource(GradientPipeline {
        view_layout,
        shader,
    });
    let mut uniforms = ViewUniforms::from_world(&mut render);
    uniforms.uniforms.push(&ViewUniform {
        clip_from_world: Mat4::IDENTITY,
        unjittered_clip_from_world: Mat4::IDENTITY,
        world_from_clip: Mat4::IDENTITY,
        world_from_view: Mat4::IDENTITY,
        view_from_world: Mat4::IDENTITY,
        clip_from_view: Mat4::IDENTITY,
        view_from_clip: Mat4::IDENTITY,
        world_position: Vec3::ZERO,
        exposure: 1.0,
        viewport: Vec4::new(0.0, 0.0, 160.0, 80.0),
        main_pass_viewport: Vec4::new(0.0, 0.0, 160.0, 80.0),
        frustum: [Vec4::ZERO; 6],
        lod_view_world_position: Vec3::ZERO,
        color_grading: ColorGrading::default().into(),
        mip_bias: 0.0,
        frame_count: 0,
    });
    uniforms.uniforms.write_buffer(&device, &queue);
    render.insert_resource(uniforms);
    extract(&mut render, &mut extract_schedule);
    let camera = render
        .resource::<ExtractedGradients>()
        .items
        .get(&MainEntity::from(entity))
        .unwrap()
        .0;
    let retained = RetainedViewEntity::new(MainEntity::from(entity), None, 0);
    render.entity_mut(camera).insert((
        UiCameraView(camera),
        ExtractedView {
            retained_view_entity: retained,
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
    queue_schedule.add_systems(queue_gradient);
    let mut prepare_schedule = Schedule::default();
    prepare_schedule.add_systems(prepare_gradient);
    let mut previous = None;
    for (stage, radius, expected_valid) in [
        ("valid", 40.0, true),
        ("invalid", f32::MIN_POSITIVE / 2.0, false),
        ("recovered", 20.0, true),
    ] {
        render
            .resource_mut::<MainWorld>()
            .entity_mut(entity)
            .insert(radial_gradient(radius));
        extract(&mut render, &mut extract_schedule);
        let render_entity = extracted(&render, entity).0;
        if let Some(previous) = previous {
            assert_ne!(render_entity, previous);
            assert!(render.get_entity(previous).is_err());
        }
        render
            .resource_mut::<ViewSortedRenderPhases<TransparentUi>>()
            .prepare_for_new_frame(retained);
        queue_schedule.run(&mut render);
        prepare_schedule.run(&mut render);
        let phases = render.resource::<ViewSortedRenderPhases<TransparentUi>>();
        let phase = phases.get(&retained).unwrap();
        assert_eq!(phase.items.len(), 1);
        let item = &phase.items[0];
        assert_eq!(item.entity(), render_entity);
        assert_eq!(item.main_entity(), MainEntity::from(entity));
        assert_eq!(!item.batch_range().is_empty(), expected_valid);
        assert_eq!(
            render.get::<GradientBatch>(render_entity).is_some(),
            expected_valid
        );
        if !expected_valid {
            assert!(matches!(
                extracted(&render, entity).1.resolved_gradient,
                ResolvedGradient::InvalidRadial(RadialNumericError::Radius)
            ));
            assert!(render.resource::<GradientMeta>().vertices.is_empty());
            assert!(render.resource::<GradientMeta>().indices.is_empty());
        }
        println!(
            "native gradient {stage}: original main entity retained, batch={:?}",
            item.batch_range()
        );
        previous = Some(render_entity);
    }
    assert_compositing_preparation(&mut render, &mut prepare_schedule, entity, camera, retained);
    continuous_image::assert_original_preparation(&mut render, ui_shader);
}

#[test]
#[ignore = "requires a native GPU"]
fn native_gradient_compositing_preparation() {
    let mut app = App::new();
    app.add_plugins((
        TaskPoolPlugin::default(),
        AssetPlugin::default(),
        ImagePlugin::default(),
        MeshPlugin,
        RenderPlugin {
            synchronous_pipeline_compilation: true,
            ..Default::default()
        },
    ));
    app.finish();
    app.cleanup();
    let device = app.world().resource::<RenderDevice>().clone();
    let queue = app.world().resource::<RenderQueue>().clone();
    println!(
        "gradient compositing device: {:?}",
        &**app.world().resource::<RenderAdapterInfo>()
    );
    let mut cache = app
        .sub_app_mut(RenderApp)
        .world_mut()
        .remove_resource::<PipelineCache>()
        .unwrap();
    let (shaders, shader, _, ui_shader) = shader_assets();
    for (id, shader) in shaders.iter() {
        cache.set_shader(id, shader.clone());
    }
    assert_invalid_radial_is_not_prepared(device, queue, cache, shader, ui_shader);
}

fn assert_compositing_preparation(
    render: &mut World,
    prepare: &mut Schedule,
    main: Entity,
    camera: Entity,
    phase: RetainedViewEntity,
) {
    let pair = (extracted(render, main).0, MainEntity::from(main));
    let local = render
        .spawn((
            ExtractedView {
                retained_view_entity: RetainedViewEntity::new(pair.1, None, 2),
                clip_from_view: Mat4::IDENTITY,
                world_from_view: Default::default(),
                clip_from_world: None,
                target_format: TextureFormat::Rgba8UnormSrgb,
                viewport: UVec4::new(0, 0, 160, 80),
                color_grading: ColorGrading::default(),
                invert_culling: false,
            },
            // The fixture's real uniform writer above wrote entry zero; full scheduling
            // and local-view ownership are covered by the consuming renderer's tests.
            ViewUniformOffset { offset: 0 },
        ))
        .id();
    let readiness = |render: &World| {
        let item = &render.resource::<ViewSortedRenderPhases<TransparentUi>>()[&phase].items[&pair];
        gradient_readiness(render, phase, local, item, camera)
    };
    render.resource_mut::<PipelineCache>().process_queue();
    assert_eq!(readiness(render), Ok(GradientReadiness::Ready));
    println!("gradient compositing original prepare: Ready");

    render.entity_mut(local).remove::<ViewUniformOffset>();
    assert_eq!(readiness(render), Ok(GradientReadiness::Waiting));
    render
        .entity_mut(local)
        .insert(ViewUniformOffset { offset: 0 });
    render
        .get_mut::<ExtractedView>(local)
        .unwrap()
        .target_format = TextureFormat::Rgba16Float;
    assert_eq!(readiness(render), Err(GradientQueryError::Stale));
    render
        .get_mut::<ExtractedView>(local)
        .unwrap()
        .target_format = TextureFormat::Rgba8UnormSrgb;

    let binding = render
        .resource_mut::<GradientMeta>()
        .view_bind_group
        .take()
        .unwrap();
    assert_eq!(readiness(render), Ok(GradientReadiness::Waiting));
    render.resource_mut::<GradientMeta>().view_bind_group = Some(binding);
    let batch = render.entity_mut(pair.0).take::<GradientBatch>().unwrap();
    assert_eq!(readiness(render), Ok(GradientReadiness::Waiting));
    render.entity_mut(pair.0).insert(GradientBatch {
        range: batch.range.start..batch.range.end - 1,
    });
    assert_eq!(readiness(render), Err(GradientQueryError::Stale));
    render.entity_mut(pair.0).insert(batch);
    assert_eq!(readiness(render), Ok(GradientReadiness::Ready));
    println!("gradient compositing missing offset/binding/batch and wrong target/range: rejected");

    let uniforms = render.remove_resource::<ViewUniforms>().unwrap();
    let absent_uniforms = ViewUniforms::from_world(render);
    render.insert_resource(absent_uniforms);
    prepare.run(render);
    assert_eq!(readiness(render), Ok(GradientReadiness::Waiting));
    assert!(render.resource::<GradientMeta>().view_bind_group.is_none());
    assert!(render.resource::<GradientMeta>().vertices.is_empty());
    assert!(render.resource::<GradientMeta>().indices.is_empty());
    assert!(render.get::<GradientBatch>(pair.0).is_some());
    assert_eq!(
        render.resource::<ViewSortedRenderPhases<TransparentUi>>()[&phase].items[&pair].batch_range,
        0..0,
    );
    render.insert_resource(uniforms);
    prepare.run(render);
    assert_eq!(readiness(render), Ok(GradientReadiness::Ready));
    println!("gradient compositing missing current view binding: old batch cannot qualify");

    for clip in [
        CalculatedClip::FullyClipped,
        CalculatedClip::Rects(
            [bevy_ui::CalculatedClipRect {
                rect: Rect::new(80.0, -40.0, 80.0, 40.0),
                world_to_clip_local: Affine2::IDENTITY,
            }]
            .into_iter()
            .collect(),
        ),
    ] {
        render
            .resource_mut::<ExtractedGradients>()
            .items
            .get_mut(&pair.1)
            .unwrap()
            .1
            .get_mut(&pair.0)
            .unwrap()
            .clip = Some(clip);
        prepare.run(render);
        assert_eq!(readiness(render), Ok(GradientReadiness::NoOp));
        assert!(render.resource::<GradientMeta>().indices.is_empty());
        assert!(
            render.resource::<ViewSortedRenderPhases<TransparentUi>>()[&phase].items[&pair]
                .batch_range
                .is_empty()
        );
    }
    println!("gradient compositing actual empty clip and zero-area polygon: NoOp");

    let original_geometry = {
        let mut extracted = render.resource_mut::<ExtractedGradients>();
        let gradient = extracted
            .items
            .get_mut(&pair.1)
            .unwrap()
            .1
            .get_mut(&pair.0)
            .unwrap();
        let original = (gradient.rect, gradient.transform);
        gradient.rect = Rect::new(0.0, 0.0, f32::MAX, 80.0);
        gradient.transform = Affine2::from_scale(Vec2::new(4.0, 1.0));
        gradient.clip = Some(CalculatedClip::FullyClipped);
        original
    };
    prepare.run(render);
    assert_eq!(readiness(render), Err(GradientQueryError::Invalid));
    assert!(render.resource::<GradientMeta>().vertices.is_empty());
    assert!(render.resource::<GradientMeta>().indices.is_empty());
    assert!(
        render.resource::<ViewSortedRenderPhases<TransparentUi>>()[&phase].items[&pair]
            .batch_range
            .is_empty()
    );
    println!(
        "gradient compositing overflowed physical corners remain Invalid before full clipping"
    );
    {
        let mut extracted = render.resource_mut::<ExtractedGradients>();
        let gradient = extracted
            .items
            .get_mut(&pair.1)
            .unwrap()
            .1
            .get_mut(&pair.0)
            .unwrap();
        (gradient.rect, gradient.transform) = original_geometry;
    }

    {
        let mut extracted = render.resource_mut::<ExtractedGradients>();
        let gradient = extracted
            .items
            .get_mut(&pair.1)
            .unwrap()
            .1
            .get_mut(&pair.0)
            .unwrap();
        gradient.resolved_gradient = ResolvedGradient::InvalidRadial(RadialNumericError::Radius);
    }
    prepare.run(render);
    assert_eq!(readiness(render), Err(GradientQueryError::Invalid));
    assert!(render.resource::<GradientMeta>().indices.is_empty());
    println!("gradient compositing invalid radial remains error under empty clipping");
    {
        let mut extracted = render.resource_mut::<ExtractedGradients>();
        let gradient = extracted
            .items
            .get_mut(&pair.1)
            .unwrap()
            .1
            .get_mut(&pair.0)
            .unwrap();
        gradient.resolved_gradient = ResolvedGradient::RadialNormalized {
            center: Vec2::ZERO,
            radii: Vec2::new(20.0, 60.0),
        };
        gradient.clip = None;
    }
    prepare.run(render);
    assert_eq!(readiness(render), Ok(GradientReadiness::Ready));

    let stops = {
        let mut extracted = render.resource_mut::<ExtractedGradients>();
        mem::take(
            &mut extracted
                .items
                .get_mut(&pair.1)
                .unwrap()
                .1
                .get_mut(&pair.0)
                .unwrap()
                .stops,
        )
    };
    prepare.run(render);
    assert_eq!(readiness(render), Ok(GradientReadiness::NoOp));
    assert!(render.resource::<GradientMeta>().indices.is_empty());
    render
        .resource_mut::<ExtractedGradients>()
        .items
        .get_mut(&pair.1)
        .unwrap()
        .1
        .get_mut(&pair.0)
        .unwrap()
        .stops = stops;

    let duplicate_phase = RetainedViewEntity::new(pair.1, None, 3);
    {
        let mut phases = render.resource_mut::<ViewSortedRenderPhases<TransparentUi>>();
        let original = &phases[&phase].items[&pair];
        let duplicate = TransparentUi {
            entity: original.entity,
            sort_key: original.sort_key,
            draw_function: original.draw_function,
            pipeline: original.pipeline,
            batch_range: 9..10,
            extra_index: PhaseItemExtraIndex::None,
            indexed: true,
        };
        phases.prepare_for_new_frame(duplicate_phase);
        phases
            .get_mut(&duplicate_phase)
            .unwrap()
            .add_transient(duplicate);
    }
    prepare.run(render);
    assert_eq!(readiness(render), Err(GradientQueryError::Invalid));
    let phases = render.resource::<ViewSortedRenderPhases<TransparentUi>>();
    for phase in [phase, duplicate_phase] {
        assert!(phases[&phase].items[&pair].batch_range.is_empty());
    }
    assert!(render.resource::<GradientMeta>().indices.is_empty());
    render
        .resource_mut::<ViewSortedRenderPhases<TransparentUi>>()
        .remove(&duplicate_phase);
    prepare.run(render);
    assert_eq!(readiness(render), Ok(GradientReadiness::Ready));
    println!("gradient compositing duplicate pair: every phase invalid, next pass recovers");

    // The same item can move to the group's local phase; replay does not copy it.
    let group_phase = RetainedViewEntity::new(pair.1, None, 4);
    {
        let mut phases = render.resource_mut::<ViewSortedRenderPhases<TransparentUi>>();
        let original = phases
            .get_mut(&phase)
            .unwrap()
            .items
            .shift_remove(&pair)
            .unwrap();
        phases.prepare_for_new_frame(group_phase);
        phases
            .get_mut(&group_phase)
            .unwrap()
            .add_transient(original);
    }
    prepare.run(render);
    let phases = render.resource::<ViewSortedRenderPhases<TransparentUi>>();
    assert_eq!(
        gradient_readiness(
            render,
            group_phase,
            local,
            &phases[&group_phase].items[&pair],
            camera
        ),
        Ok(GradientReadiness::Ready),
    );
    println!("gradient compositing moved original pair: new phase Ready");
}
