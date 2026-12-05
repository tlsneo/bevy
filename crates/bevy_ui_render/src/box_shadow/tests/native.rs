use super::*;
#[path = "continuous.rs"]
mod continuous;
use bevy_app::TaskPoolPlugin;
use bevy_asset::AssetPlugin;
use bevy_image::ImagePlugin;
use bevy_math::{Mat4, UVec4, Vec3, Vec4};
use bevy_mesh::MeshPlugin;
use bevy_render::{
    renderer::RenderAdapterInfo,
    settings::{Backends, RenderCreation, WgpuSettings},
    RenderPlugin,
};
use std::{path::PathBuf, sync::mpsc, time::Duration};

const WIDTH: u32 = 256;
const HEIGHT: u32 = 192;

fn shader_assets() -> (Assets<Shader>, Handle<Shader>) {
    let mut shaders = Assets::default();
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
            "embedded://bevy_render/globals.wesl",
            include_str!("../../../../bevy_render/src/globals.wesl"),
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
        shaders.add(Shader::from_wesl(source, path));
    }
    let shadow = shaders.add(Shader::from_wesl(
        include_str!("../../box_shadow.wesl"),
        "embedded://bevy_ui_render/box_shadow.wesl",
    ));
    (shaders, shadow)
}

struct Fixture {
    _app: App,
    _shaders: Assets<Shader>,
    world: World,
    extract: Schedule,
    queue: Schedule,
    prepare: Schedule,
    main: Entity,
    camera: Entity,
    phase: RetainedViewEntity,
    texture: Texture,
    view: TextureView,
    evidence: Option<PathBuf>,
}

impl Fixture {
    fn new() -> Self {
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            AssetPlugin::default(),
            ImagePlugin::default(),
            MeshPlugin,
            RenderPlugin {
                synchronous_pipeline_compilation: true,
                render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                    backends: Some(Backends::METAL),
                    ..Default::default()
                })),
                ..Default::default()
            },
        ));
        app.finish();
        app.cleanup();
        let device = app.world().resource::<RenderDevice>().clone();
        let queue = app.world().resource::<RenderQueue>().clone();
        println!(
            "inset native adapter={:?} output={WIDTH}x{HEIGHT} format=Rgba8Unorm samples={}",
            &**app.world().resource::<RenderAdapterInfo>(),
            BoxShadowSamples::default().0
        );
        assert_eq!(BoxShadowSamples::default().0, 4);
        let mut cache = app
            .sub_app_mut(RenderApp)
            .world_mut()
            .remove_resource::<PipelineCache>()
            .unwrap();
        let (shaders, shader) = shader_assets();
        for (id, shader) in shaders.iter() {
            cache.set_shader(id, shader.clone());
        }
        let (mut world, mut extract_schedule, main) = extraction_fixture(inset());
        world
            .resource_mut::<MainWorld>()
            .entity_mut(main)
            .insert(UiGlobalTransform::from_xy(128.0, 96.0));
        extract(&mut world, &mut extract_schedule);
        let camera = world.resource::<ExtractedBoxShadows>().box_shadows[&MainEntity::from(main)].0;
        world.insert_resource(device.clone());
        world.insert_resource(queue.clone());
        world.insert_resource(cache);
        world.init_resource::<BoxShadowMeta>();
        world.init_resource::<SpecializedRenderPipelines<BoxShadowPipeline>>();
        world.init_resource::<ViewSortedRenderPhases<TransparentUi>>();
        world.init_resource::<DrawFunctions<TransparentUi>>();
        let draw = RenderCommandState::<TransparentUi, DrawBoxShadows>::new(&mut world);
        world
            .resource::<DrawFunctions<TransparentUi>>()
            .write()
            .add_with::<DrawBoxShadows, _>(draw);
        world.insert_resource(BoxShadowPipeline {
            view_layout: BindGroupLayoutDescriptor::new(
                "box_shadow_view_layout",
                &BindGroupLayoutEntries::single(
                    ShaderStages::VERTEX_FRAGMENT,
                    uniform_buffer::<ViewUniform>(true),
                ),
            ),
            shader,
        });
        let clip = Mat4::from_cols(
            Vec4::new(2.0 / WIDTH as f32, 0.0, 0.0, 0.0),
            Vec4::new(0.0, -2.0 / HEIGHT as f32, 0.0, 0.0),
            Vec4::Z,
            Vec4::new(-1.0, 1.0, 0.0, 1.0),
        );
        let mut uniforms = ViewUniforms::from_world(&mut world);
        uniforms.uniforms.push(&ViewUniform {
            clip_from_world: clip,
            unjittered_clip_from_world: clip,
            world_from_clip: clip.inverse(),
            world_from_view: Mat4::IDENTITY,
            view_from_world: Mat4::IDENTITY,
            clip_from_view: clip,
            view_from_clip: clip.inverse(),
            world_position: Vec3::ZERO,
            exposure: 1.0,
            viewport: Vec4::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32),
            main_pass_viewport: Vec4::new(0.0, 0.0, WIDTH as f32, HEIGHT as f32),
            frustum: [Vec4::ZERO; 6],
            lod_view_world_position: Vec3::ZERO,
            color_grading: ColorGrading::default().into(),
            mip_bias: 0.0,
            frame_count: 0,
        });
        uniforms.uniforms.write_buffer(&device, &queue);
        world.insert_resource(uniforms);
        let phase = RetainedViewEntity::new(MainEntity::from(main), None, 0);
        world.entity_mut(camera).insert((
            UiCameraView(camera),
            ViewUniformOffset { offset: 0 },
            ExtractedView {
                retained_view_entity: phase,
                clip_from_view: clip,
                world_from_view: Default::default(),
                clip_from_world: Some(clip),
                target_format: TextureFormat::Rgba8Unorm,
                viewport: UVec4::new(0, 0, WIDTH, HEIGHT),
                color_grading: ColorGrading::default(),
                invert_culling: false,
            },
        ));
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("native inset pixels"),
            size: Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        let mut queue_schedule = Schedule::default();
        queue_schedule.add_systems(queue_shadows);
        let mut prepare_schedule = Schedule::default();
        prepare_schedule.add_systems(prepare_shadows);
        let evidence = std::env::var_os("SYRUP_INSET_EVIDENCE").map(PathBuf::from);
        if let Some(path) = &evidence {
            assert!(path.is_dir());
        }
        Self {
            _app: app,
            _shaders: shaders,
            world,
            extract: extract_schedule,
            queue: queue_schedule,
            prepare: prepare_schedule,
            main,
            camera,
            phase,
            texture,
            view,
            evidence,
        }
    }

    fn frame(&mut self, label: &str) -> Vec<u8> {
        extract(&mut self.world, &mut self.extract);
        self.world
            .resource_mut::<ViewSortedRenderPhases<TransparentUi>>()
            .prepare_for_new_frame(self.phase);
        self.queue.run(&mut self.world);
        self.world
            .resource_mut::<ViewSortedRenderPhases<TransparentUi>>()
            .get_mut(&self.phase)
            .unwrap()
            .sort();
        self.world.resource_mut::<PipelineCache>().process_queue();
        self.prepare.run(&mut self.world);
        let device = self.world.resource::<RenderDevice>();
        let queue = self.world.resource::<RenderQueue>();
        let phase = &self
            .world
            .resource::<ViewSortedRenderPhases<TransparentUi>>()[&self.phase];
        for item in phase.items.values() {
            let shadow = &self.world.resource::<ExtractedBoxShadows>().box_shadows[&item.entity.1]
                .1[&item.entity.0];
            let offset = if matches!(shadow.kind, BoxShadowKind::Outer) {
                -0.1_f32
            } else {
                0.025_f32
            };
            assert_eq!(item.sort_key, FloatOrd(1.0 + offset));
            println!(
                "inset native {label} pair={:?} kind={:?} key={:?} stride={}",
                item.entity,
                shadow.kind,
                item.sort_key,
                item.batch_range.len()
            );
        }
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("native shadow draw"),
        });
        {
            let pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("native shadow draw"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Default::default()),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = TrackedRenderPass::new(device, pass);
            phase.render(&mut pass, &self.world, self.camera).unwrap();
        }
        let byte_size = u64::from(WIDTH * HEIGHT * 4);
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("native shadow readback"),
            size: byte_size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(WIDTH * 4),
                    rows_per_image: Some(HEIGHT),
                },
            },
            Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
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
        let mapped = slice.get_mapped_range().unwrap();
        let bytes = mapped.to_vec();
        drop(mapped);
        buffer.unmap();
        if let Some(path) = &self.evidence {
            let path = path.join(format!("inset-native-{label}.rgba"));
            std::fs::write(&path, &bytes).unwrap();
            println!("inset native {label} pixels={}", path.display());
        }
        bytes
    }
}

fn coverage(point: [f64; 2], size: [f64; 2], radii: [[f64; 2]; 4]) -> f64 {
    let corner = match (point[0] > 0.0, point[1] > 0.0) {
        (false, false) => 0,
        (true, false) => 1,
        (true, true) => 2,
        _ => 3,
    };
    let radius = radii[corner];
    let straight = [
        point[0].abs() - size[0] / 2.0,
        point[1].abs() - size[1] / 2.0,
    ];
    let q = [straight[0] + radius[0], straight[1] + radius[1]];
    let distance = if radius[0] > 0.0 && radius[1] > 0.0 && q[0] > 0.0 && q[1] > 0.0 {
        let norm = [q[0] / radius[0], q[1] / radius[1]];
        (norm[0].powi(2) + norm[1].powi(2) - 1.0)
            / (2.0 * (norm[0] / radius[0]).hypot(norm[1] / radius[1]))
    } else {
        straight[0].max(straight[1])
    };
    (0.5 - distance).clamp(0.0, 1.0)
}

// Independent f64 Simpson integration of the normal density, without the shader erf polynomial.
fn cdf(value: f64) -> f64 {
    if value <= -8.0 {
        return 0.0;
    }
    if value >= 8.0 {
        return 1.0;
    }
    let a = -8.0;
    let step = (value - a) / 256.0;
    let density = |x: f64| (-0.5 * x * x).exp() / (2.0 * core::f64::consts::PI).sqrt();
    let mut result = density(a) + density(value);
    for i in 1..256 {
        result += (if i % 2 == 0 { 2.0 } else { 4.0 }) * density(a + f64::from(i) * step);
    }
    result * step / 3.0
}

fn hole_integral(
    point: [f64; 2],
    size: [f64; 2],
    radii: [[f64; 2]; 4],
    sigma: f64,
    samples: u32,
) -> f64 {
    let q = [point[0] / sigma, point[1] / sigma];
    let half = [size[0] / (2.0 * sigma), size[1] / (2.0 * sigma)];
    let radii = radii.map(|r| [r[0] / sigma, r[1] / sigma]);
    let start = (-3.0_f64).max(q[1] - half[1]);
    let end = 3.0_f64.min(q[1] + half[1]);
    if end <= start {
        return 0.0;
    }
    let step = (end - start) / f64::from(samples);
    let mut sum = 0.0;
    for i in 0..samples {
        let z = start + (f64::from(i) + 0.5) * step;
        let y = q[1] - z;
        if y.abs() >= half[1] {
            continue;
        }
        let cut = |r: [f64; 2]| {
            let depth = half[1] - y.abs();
            if r[0] == 0.0 || r[1] == 0.0 || depth >= r[1] {
                0.0
            } else {
                r[0] * (1.0 - (1.0 - ((r[1] - depth) / r[1]).powi(2)).max(0.0).sqrt())
            }
        };
        let left = -half[0] + cut(radii[if y > 0.0 { 3 } else { 0 }]);
        let right = half[0] - cut(radii[if y > 0.0 { 2 } else { 1 }]);
        sum += (cdf(q[0] - left) - cdf(q[0] - right)) * (-0.5 * z * z).exp()
            / (2.0 * core::f64::consts::PI).sqrt()
            * step;
    }
    sum.clamp(0.0, 1.0)
}

fn expected_alpha(
    x: u32,
    y: u32,
    offset: [f64; 2],
    spread: f64,
    blur: f64,
    samples: u32,
    outer: bool,
) -> f64 {
    let point = [f64::from(x) + 0.5 - 128.0, f64::from(y) + 0.5 - 96.0];
    if outer {
        return hole_integral(
            point,
            [160.0, 120.0],
            [[0.0; 2]; 4],
            blur.max(0.01),
            samples,
        );
    }
    // Independent known padding box and four side-subtracted corners from the fixture.
    let point = [point[0] + 6.0, point[1] - 4.0];
    let size = [134.0, 102.0];
    if point[0].abs() > 67.0 || point[1].abs() > 51.0 {
        return 0.0;
    }
    let radii = [[13.0, 11.0], [7.0, 17.0], [21.0, 13.0], [5.0, 11.0]];
    let cp = coverage(point, size, radii);
    let hole_size = [size[0] - 2.0 * spread, size[1] - 2.0 * spread];
    if hole_size.into_iter().any(|axis| axis <= 0.0) {
        return cp;
    }
    let hole_radii = radii.map(|r| {
        let r = [
            (r[0] - spread).clamp(0.0, hole_size[0] * 0.5),
            (r[1] - spread).clamp(0.0, hole_size[1] * 0.5),
        ];
        if r[0] == 0.0 || r[1] == 0.0 {
            [0.0; 2]
        } else {
            r
        }
    });
    let h = [point[0] - offset[0], point[1] - offset[1]];
    if blur == 0.0 {
        (cp - coverage(h, hole_size, hole_radii)).max(0.0)
    } else {
        cp * (1.0 - hole_integral(h, hole_size, hole_radii, blur.max(0.01), samples))
    }
}

#[test]
#[ignore = "requires native Metal: actual shadow extraction, queue, prepare, draw and default-four-sample pixels"]
fn native_ordinary_inset_pixels_and_failure_semantics() {
    let mut f = Fixture::new();
    let points = [
        (54, 100),
        (55, 100),
        (56, 100),
        (60, 56),
        (64, 54),
        (70, 50),
        (122, 49),
        (122, 50),
        (122, 53),
        (122, 60),
        (122, 100),
        (122, 144),
        (122, 149),
        (122, 150),
        (180, 50),
        (184, 54),
        (188, 100),
        (187, 100),
        (183, 144),
        (181, 147),
        (60, 146),
        (56, 149),
        (200, 96),
        (250, 180),
    ];
    let mut max_native_error = 0.0_f64;
    let mut max_four_sample_error = 0.0_f64;
    for (label, offset, spread, blur, outer) in [
        ("hard-asymmetric", [3.0, -7.0], 4.0, 0.0, false),
        ("coincident-noop", [0.0, 0.0], 0.0, 0.0, false),
        ("empty-hole-hard", [3.0, -7.0], 1000.0, 0.0, false),
        ("empty-hole-blur", [3.0, -7.0], 1000.0, 12.0, false),
        ("sigma-four", [3.0, -7.0], 4.0, 4.0, false),
        ("sigma-twelve-expanded", [-8.0, 6.0], -6.0, 12.0, false),
        ("sigma-huge", [3.0, -7.0], 4.0, 1e20, false),
        ("outer-original", [0.0, 0.0], 0.0, 4.0, true),
    ] {
        let mut actual_node = node();
        if outer {
            actual_node.border_radius = ResolvedBorderRadius::ZERO;
        }
        f.world
            .resource_mut::<MainWorld>()
            .entity_mut(f.main)
            .insert((
                actual_node,
                BoxShadow(vec![ShadowStyle {
                    color: Color::WHITE,
                    x_offset: Val::Px(offset[0] as f32),
                    y_offset: Val::Px(offset[1] as f32),
                    spread_radius: Val::Px(spread as f32),
                    blur_radius: Val::Px(blur as f32),
                    inset: !outer,
                }]),
            ));
        let bytes = f.frame(label);
        if label == "coincident-noop" {
            assert!(
                f.world.resource::<ViewSortedRenderPhases<TransparentUi>>()[&f.phase]
                    .items
                    .is_empty()
            );
            assert!(bytes.iter().all(|value| *value == 0));
        }
        for (x, y) in points {
            let actual = f64::from(bytes[((y * WIDTH + x) * 4 + 3) as usize]) / 255.0;
            let reference4 = expected_alpha(x, y, offset, spread, blur, 4, outer);
            let reference1024 = expected_alpha(x, y, offset, spread, blur, 1024, outer);
            let native_error = (actual - reference4).abs();
            let quadrature_error = (reference4 - reference1024).abs();
            max_native_error = max_native_error.max(native_error);
            max_four_sample_error = max_four_sample_error.max(quadrature_error);
            println!("inset-pixel stage={label} point=({x},{y}) actual={actual:.7} reference4={reference4:.7} reference1024={reference1024:.7} native_error={native_error:.7} four_sample_error={quadrature_error:.7}");
            assert!(
                native_error <= 3.0 / 255.0,
                "{label} ({x},{y}): actual native default-four-sample output differs"
            );
        }
    }
    println!("inset native samples=4 max_native_error={max_native_error:.8} max_four_sample_quadrature_error={max_four_sample_error:.8}");
    // Preserve the ordinary SDF's subpixel coverage outside the hole bbox.
    // A distance>=0.5 bbox shortcut would incorrectly make this pixel opaque.
    let mut small = node();
    small.border = BorderRect::ZERO;
    small.border_radius = ResolvedBorderRadius {
        top_left: Vec2::splat(0.1),
        top_right: Vec2::splat(0.1),
        bottom_right: Vec2::splat(0.1),
        bottom_left: Vec2::splat(0.1),
    };
    let small_style = ShadowStyle {
        x_offset: Val::Px(53.1),
        y_offset: Val::Px(64.45),
        spread_radius: Val::ZERO,
        ..inset()
    };
    f.world
        .resource_mut::<MainWorld>()
        .entity_mut(f.main)
        .insert((small, BoxShadow(vec![small_style])));
    let bytes = f.frame("hard-subpixel-corner");
    assert!(matches!(
        extracted(&f.world, f.main).1.kind,
        BoxShadowKind::Inset { .. }
    ));
    let actual = f64::from(bytes[((100 * WIDTH + 100) * 4 + 3) as usize]) / 255.0;
    let reference = 1.0
        - coverage(
            [-27.5 - f64::from(53.1_f32), 4.5 - f64::from(64.45_f32)],
            [160.0, 120.0],
            [[f64::from(0.1_f32); 2]; 4],
        );
    println!("inset-pixel hard-subpixel-corner actual={actual:.7} reference={reference:.7}");
    assert!((reference - 0.8437672).abs() < 0.0001);
    assert!((actual - reference).abs() <= 1.0 / 255.0);

    // Huge hard-edge radii are harmless when the actual f32 q is zero
    // throughout P: the original SDF selects only its straight branch.
    let mut expanded = node();
    expanded.size = Vec2::splat(100.0);
    expanded.border = BorderRect::ZERO;
    expanded.border_radius = ResolvedBorderRadius {
        top_left: Vec2::splat(20.0),
        top_right: Vec2::splat(20.0),
        bottom_right: Vec2::splat(20.0),
        bottom_left: Vec2::splat(20.0),
    };
    f.world
        .resource_mut::<MainWorld>()
        .entity_mut(f.main)
        .insert((
            expanded,
            BoxShadow(vec![ShadowStyle {
                x_offset: Val::ZERO,
                y_offset: Val::ZERO,
                spread_radius: Val::Px(-1e20),
                ..inset()
            }]),
        ));
    let bytes = f.frame("hard-expanded-unselected-ellipse");
    assert!(matches!(
        extracted(&f.world, f.main).1.kind,
        BoxShadowKind::Inset { .. }
    ));
    assert!(bytes.iter().all(|value| *value == 0));

    // Finite P/H coordinates still fail when the selected shared ellipse
    // computation would form Inf * 0; clipping must not hide that failure.
    f.world
        .resource_mut::<MainWorld>()
        .entity_mut(f.main)
        .insert((
            node(),
            BoxShadow(vec![ShadowStyle {
                x_offset: Val::Px(1e30),
                y_offset: Val::Px(1e30),
                ..inset()
            }]),
            CalculatedClip::FullyClipped,
        ));
    let bytes = f.frame("invalid-hard-ellipse");
    assert!(matches!(
        extracted(&f.world, f.main).1.kind,
        BoxShadowKind::InvalidInset
    ));
    assert!(
        f.world.resource::<ViewSortedRenderPhases<TransparentUi>>()[&f.phase]
            .items
            .values()
            .all(|item| item.batch_range.is_empty())
    );
    assert!(bytes.iter().all(|value| *value == 0));

    // A truly nonempty normalized hole that flushes to zero is InvalidInset,
    // even though the real ancestor clip is empty.
    let tiny = ComputedNode {
        size: Vec2::splat(0.001),
        ..Default::default()
    };
    f.world
        .resource_mut::<MainWorld>()
        .entity_mut(f.main)
        .insert((
            tiny,
            BoxShadow(vec![ShadowStyle {
                spread_radius: Val::ZERO,
                blur_radius: Val::Px(f32::MAX),
                ..inset()
            }]),
            CalculatedClip::FullyClipped,
        ));
    let bytes = f.frame("invalid-normalized-ftz");
    assert!(matches!(
        extracted(&f.world, f.main).1.kind,
        BoxShadowKind::InvalidInset
    ));
    assert!(
        f.world.resource::<ViewSortedRenderPhases<TransparentUi>>()[&f.phase]
            .items
            .values()
            .all(|item| item.batch_range.is_empty())
    );
    assert!(bytes.iter().all(|value| *value == 0));

    // Invalid transformed geometry survives FullyClipped as InvalidInset, with no native range.
    let mut overflow = node();
    overflow.size = Vec2::new(f32::MAX, 80.0);
    overflow.border = BorderRect::ZERO;
    f.world
        .resource_mut::<MainWorld>()
        .entity_mut(f.main)
        .insert((
            overflow,
            UiGlobalTransform::from_scale(Vec2::new(4.0, 1.0)),
            BoxShadow(vec![inset()]),
            CalculatedClip::FullyClipped,
        ));
    let bytes = f.frame("invalid-fully-clipped");
    assert!(matches!(
        extracted(&f.world, f.main).1.kind,
        BoxShadowKind::InvalidInset
    ));
    assert!(
        f.world.resource::<ViewSortedRenderPhases<TransparentUi>>()[&f.phase]
            .items
            .values()
            .all(|item| item.batch_range.is_empty())
    );
    assert!(f.world.resource::<BoxShadowMeta>().vertices.is_empty());
    assert!(f.world.resource::<BoxShadowMeta>().indices.is_empty());
    assert!(bytes.iter().all(|value| *value == 0));
    // Restore the real original owner, then let actual clipping produce a legal zero range.
    f.world
        .resource_mut::<MainWorld>()
        .entity_mut(f.main)
        .insert((node(), UiGlobalTransform::from_xy(128.0, 96.0)));
    let bytes = f.frame("valid-fully-clipped");
    assert!(matches!(
        extracted(&f.world, f.main).1.kind,
        BoxShadowKind::Inset { .. }
    ));
    assert!(
        f.world.resource::<ViewSortedRenderPhases<TransparentUi>>()[&f.phase]
            .items
            .values()
            .all(|item| item.batch_range.is_empty())
    );
    assert!(bytes.iter().all(|value| *value == 0));
    continuous::assert_continuous_pixels(&mut f);
}
