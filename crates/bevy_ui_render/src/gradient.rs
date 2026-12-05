use core::{
    f32::consts::{FRAC_PI_2, PI, TAU},
    hash::Hash,
    ops::Range,
};

use super::shader_flags::BORDER_ALL;
use crate::clipping::clip_polygon;
use crate::*;
use bevy_asset::*;
use bevy_color::{ColorToComponents, Hsla, Hsva, LinearRgba, Okhsla, Oklaba, Oklcha, Srgba};
use bevy_ecs::{
    prelude::Component,
    system::{
        lifetimeless::{Read, SRes},
        *,
    },
};
use bevy_math::{
    ops::{cos, sin},
    FloatOrd, Rect, Vec2,
};
use bevy_math::{Affine2, Vec2Swizzles};
use bevy_mesh::VertexBufferLayout;
use bevy_render::{
    render_phase::*,
    render_resource::{binding_types::uniform_buffer, *},
    renderer::{RenderDevice, RenderQueue},
    view::*,
    Extract, ExtractSchedule, Render, RenderSystems,
};
use bevy_render::{GpuResourceAppExt, RenderStartup};
use bevy_shader::Shader;
use bevy_sprite::BorderRect;
use bevy_ui::{
    BackgroundGradient, BorderGradient, ColorStop, ComputedStackIndex, ComputedUiRenderTargetInfo,
    ConicGradient, Gradient, InterpolationColorSpace, LinearGradient, RadialGradient,
    RadialGradientShape, ResolvedBorderRadius, Val, ValContext,
};
use bevy_utils::default;
use bytemuck::{Pod, Zeroable};

pub struct GradientPlugin;

impl Plugin for GradientPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "gradient.wesl");

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_render_command::<TransparentUi, DrawGradientFns>()
                .init_resource::<ExtractedGradients>()
                .init_gpu_resource::<GradientMeta>()
                .init_gpu_resource::<SpecializedRenderPipelines<GradientPipeline>>()
                .add_systems(RenderStartup, init_gradient_pipeline)
                .add_systems(
                    ExtractSchedule,
                    extract_gradients
                        .in_set(RenderUiSystems::ExtractGradient)
                        .after(extract_uinode_background_colors),
                )
                .add_systems(
                    Render,
                    (
                        queue_gradient.in_set(RenderSystems::Queue),
                        prepare_gradient.in_set(RenderSystems::PrepareBindGroups),
                    ),
                );
        }
    }
}

#[derive(Component)]
pub struct GradientBatch {
    pub range: Range<u32>,
}

#[derive(Resource)]
pub struct GradientMeta {
    vertices: RawBufferVec<UiGradientVertex>,
    indices: RawBufferVec<u32>,
    view_bind_group: Option<BindGroup>,
    prepared: HashMap<(Entity, MainEntity), Result<PreparedGradient, GradientQueryError>>,
}

impl Default for GradientMeta {
    fn default() -> Self {
        Self {
            vertices: RawBufferVec::new(BufferUsages::VERTEX),
            indices: RawBufferVec::new(BufferUsages::INDEX),
            view_bind_group: None,
            prepared: HashMap::default(),
        }
    }
}

#[derive(Resource)]
pub struct GradientPipeline {
    pub view_layout: BindGroupLayoutDescriptor,
    pub shader: Handle<Shader>,
}

pub fn init_gradient_pipeline(mut commands: Commands, asset_server: Res<AssetServer>) {
    let view_layout = BindGroupLayoutDescriptor::new(
        "ui_gradient_view_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::VERTEX_FRAGMENT,
            uniform_buffer::<ViewUniform>(true),
        ),
    );

    commands.insert_resource(GradientPipeline {
        view_layout,
        shader: load_embedded_asset!(asset_server.as_ref(), "gradient.wesl"),
    });
}

pub fn compute_gradient_line_length(angle: f32, size: Vec2) -> f32 {
    let center = 0.5 * size;
    let v = Vec2::new(sin(angle), -cos(angle));

    let (pos_corner, neg_corner) = if v.x >= 0.0 && v.y <= 0.0 {
        (size.with_y(0.), size.with_x(0.))
    } else if v.x >= 0.0 && v.y > 0.0 {
        (size, Vec2::ZERO)
    } else if v.x < 0.0 && v.y <= 0.0 {
        (Vec2::ZERO, size)
    } else {
        (size.with_x(0.), size.with_y(0.))
    };

    let t_pos = (pos_corner - center).dot(v);
    let t_neg = (neg_corner - center).dot(v);

    (t_pos - t_neg).abs()
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub struct UiGradientPipelineKey {
    anti_alias: bool,
    color_space: InterpolationColorSpace,
    pub target_format: TextureFormat,
}

impl SpecializedRenderPipeline for GradientPipeline {
    type Key = UiGradientPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let vertex_layout = VertexBufferLayout::from_vertex_formats(
            VertexStepMode::Vertex,
            vec![
                // position
                VertexFormat::Float32x3,
                // uv
                VertexFormat::Float32x2,
                // flags
                VertexFormat::Uint32,
                // border radius x values (top left, top right, bottom right, bottom left)
                VertexFormat::Float32x4,
                // border radius y values (top left, top right, bottom right, bottom left)
                VertexFormat::Float32x4,
                // border
                VertexFormat::Float32x4,
                // size
                VertexFormat::Float32x2,
                // point
                VertexFormat::Float32x2,
                // start_point
                VertexFormat::Float32x2,
                // dir
                VertexFormat::Float32x2,
                // start_color
                VertexFormat::Float32x4,
                // start_len
                VertexFormat::Float32,
                // end_len
                VertexFormat::Float32,
                // end color
                VertexFormat::Float32x4,
                // hint
                VertexFormat::Float32,
            ],
        );
        let color_space = match key.color_space {
            InterpolationColorSpace::Oklaba => "IN_OKLAB",
            InterpolationColorSpace::Oklcha => "IN_OKLCH",
            InterpolationColorSpace::OklchaLong => "IN_OKLCH_LONG",
            InterpolationColorSpace::Okhsla => "IN_OKHSL",
            InterpolationColorSpace::OkhslaLong => "IN_OKHSL_LONG",
            InterpolationColorSpace::Srgba => "IN_SRGB",
            InterpolationColorSpace::LinearRgba => "IN_LINEAR_RGB",
            InterpolationColorSpace::Hsla => "IN_HSL",
            InterpolationColorSpace::HslaLong => "IN_HSL_LONG",
            InterpolationColorSpace::Hsva => "IN_HSV",
            InterpolationColorSpace::HsvaLong => "IN_HSV_LONG",
        };

        let shader_defs = if key.anti_alias {
            vec![color_space.into(), "ANTI_ALIAS".into()]
        } else {
            vec![color_space.into()]
        };

        RenderPipelineDescriptor {
            vertex: VertexState {
                shader: self.shader.clone(),
                shader_defs: shader_defs.clone(),
                buffers: vec![vertex_layout],
                ..default()
            },
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                shader_defs,
                targets: vec![Some(ColorTargetState {
                    format: key.target_format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            layout: vec![self.view_layout.clone()],
            label: Some("ui_gradient_pipeline".into()),
            ..default()
        }
    }
}

const NORMALIZED_RADIAL: u32 = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RadialNumericError {
    Geometry,
    Radius,
}

pub enum ResolvedGradient {
    Linear { angle: f32 },
    Conic { center: Vec2, start: f32 },
    Radial { center: Vec2, size: Vec2 },
    RadialNormalized { center: Vec2, radii: Vec2 },
    InvalidRadial(RadialNumericError),
}

fn resolve_explicit_radial_radius(
    value: Val,
    axis_size: f32,
    scale_factor: f32,
) -> Result<f32, RadialNumericError> {
    let physical = match value {
        Val::Px(radius) => f64::from(radius) * f64::from(scale_factor),
        Val::Percent(percent) => f64::from(axis_size) * f64::from(percent) / 100.0,
        _ => unreachable!("normalized radial axes are explicit pixels or percentages"),
    };
    let radius = physical as f32;
    if radius.is_normal() && radius > 0.0 {
        Ok(radius)
    } else {
        Err(RadialNumericError::Radius)
    }
}

fn resolve_normalized_radial(
    center: Vec2,
    axes: [Val; 2],
    size: Vec2,
    scale_factor: f32,
    stops: &[ColorStop],
) -> Result<(ResolvedGradient, Vec<(LinearRgba, f32, f32)>), RadialNumericError> {
    if !center.is_finite() || !size.is_finite() {
        return Err(RadialNumericError::Geometry);
    }
    let radii = Vec2::new(
        resolve_explicit_radial_radius(axes[0], size.x, scale_factor)?,
        resolve_explicit_radial_radius(axes[1], size.y, scale_factor)?,
    );
    let mut resolved_stops: Vec<_> = stops
        .iter()
        .map(|stop| {
            let Val::Percent(percent) = stop.point else {
                unreachable!("normalized radial stops are explicit percentages");
            };
            (
                stop.color.to_linear(),
                (f64::from(percent) / 100.0) as f32,
                stop.hint,
            )
        })
        .collect();
    resolved_stops.sort_by_key(|(_, point, _)| FloatOrd(*point));
    Ok((
        ResolvedGradient::RadialNormalized { center, radii },
        resolved_stops,
    ))
}

fn normalized_gradient_position(position: f32) -> f32 {
    if position.abs() < f32::MIN_POSITIVE {
        0.0
    } else {
        position
    }
}

fn for_each_gradient_segment(
    stops: &[(LinearRgba, f32, f32)],
    mut emit: impl FnMut((LinearRgba, f32, f32), (LinearRgba, f32, f32), u32),
) {
    let stop_at = |index: usize| {
        let (color, position, hint) = stops[index];
        (color, normalized_gradient_position(position), hint)
    };
    let first = stop_at(0);
    let mut previous_last = first;
    let mut next = 1;
    while next < stops.len() && stop_at(next).1 == first.1 {
        previous_last = stop_at(next);
        next += 1;
    }

    if next == stops.len() {
        emit(
            first,
            previous_last,
            shader_flags::FILL_START | shader_flags::FILL_END,
        );
        return;
    }

    let mut interval_flags = if next == 1 {
        shader_flags::FILL_START
    } else {
        emit(first, first, shader_flags::FILL_START);
        0
    };
    while next < stops.len() {
        let run_start = next;
        let next_first = stop_at(next);
        let mut next_last = next_first;
        next += 1;
        while next < stops.len() && stop_at(next).1 == next_first.1 {
            next_last = stop_at(next);
            next += 1;
        }
        let final_run = next == stops.len();
        let repeated = next - run_start > 1;
        if final_run && !repeated {
            interval_flags |= shader_flags::FILL_END;
        }
        emit(previous_last, next_first, interval_flags);
        if final_run && repeated {
            emit(next_last, next_last, shader_flags::FILL_END);
        }
        previous_last = next_last;
        interval_flags = 0;
    }
}

fn linear_gradient_origin(angle: f32, size: Vec2) -> ([f32; 2], [f32; 2]) {
    let direction = [sin(angle), -cos(angle)];
    let half_size = 0.5 * size;
    let origin = [
        if direction[0] >= 0.0 {
            -half_size.x
        } else {
            half_size.x
        },
        if direction[1] >= 0.0 {
            -half_size.y
        } else {
            half_size.y
        },
    ];
    (origin, direction)
}

fn conic_start_direction(start: f32) -> [f32; 2] {
    let start = start.rem_euclid(TAU);
    if start == 0.0 || start == TAU {
        [0.0, -1.0]
    } else if start == FRAC_PI_2 {
        [1.0, 0.0]
    } else if start == PI {
        [0.0, 1.0]
    } else if start == 3.0 * FRAC_PI_2 {
        [-1.0, 0.0]
    } else {
        [sin(start), -cos(start)]
    }
}

pub struct ExtractedGradient {
    pub corner: ExtractedCorner,
    pub stack_index: u32,
    pub transform: Affine2,
    pub rect: Rect,
    pub clip: Option<CalculatedClip>,
    pub stops: Vec<(LinearRgba, f32, f32)>,
    pub node_type: NodeType,
    /// Border radius of the UI node.
    /// Ordering: top left, top right, bottom right, bottom left.
    pub border_radius: ResolvedBorderRadius,
    /// Border thickness of the UI node.
    /// Ordering: left, top, right, bottom.
    pub border: BorderRect,
    pub resolved_gradient: ResolvedGradient,
    pub color_space: InterpolationColorSpace,
}

/// A render-world resource that stores all gradients in the scene.
#[derive(Resource, Default)]
pub struct ExtractedGradients {
    /// The list of gradients grouped by their main-world entity, along with each group's target camera entity.
    ///
    /// This is a two-level data structure so that we can quickly remove all
    /// gradients associated with a main-world entity when it changes.
    pub items: MainEntityHashMap<(Entity, EntityIndexMap<ExtractedGradient>)>,
}

/// Geometry from the actual extracted gradient, in physical UI coordinates.
pub struct GradientGeometry<'a> {
    pub camera: Entity,
    pub rect: Rect,
    pub transform: Affine2,
    pub clip: Option<&'a CalculatedClip>,
}

/// A gradient item could not be identified or its actual data is invalid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradientQueryError {
    Missing,
    Stale,
    Invalid,
}

/// The result of the original gradient preparation for this render pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradientReadiness {
    NoOp,
    Waiting,
    Ready,
}

struct PreparedGradient {
    phase: RetainedViewEntity,
    camera: Entity,
    pipeline: CachedRenderPipelineId,
    batch_range: Range<u32>,
    output: PreparedGradientOutput,
}

enum PreparedGradientOutput {
    Waiting,
    NoOp,
    Ready {
        indices: Range<u32>,
        vertices: Range<u32>,
    },
}

/// Returns the ID of the registered gradient render-command tuple.
pub fn gradient_draw_id(world: &World) -> Option<DrawFunctionId> {
    world
        .get_resource::<DrawFunctions<TransparentUi>>()?
        .read()
        .get_id::<DrawGradientFns>()
}

fn validate_gradient_geometry(gradient: &ExtractedGradient) -> Result<(), GradientQueryError> {
    if matches!(
        gradient.resolved_gradient,
        ResolvedGradient::InvalidRadial(_)
    ) || !gradient.rect.min.is_finite()
        || !gradient.rect.max.is_finite()
        || !gradient.transform.is_finite()
    {
        return Err(GradientQueryError::Invalid);
    }
    Ok(())
}

/// Reads the original extracted item; it does not resolve author properties again.
pub fn gradient_geometry<'w>(
    world: &'w World,
    item: &TransparentUi,
    camera: Entity,
) -> Result<GradientGeometry<'w>, GradientQueryError> {
    if item.draw_function != gradient_draw_id(world).ok_or(GradientQueryError::Missing)? {
        return Err(GradientQueryError::Stale);
    }
    let extracted = world
        .get_resource::<ExtractedGradients>()
        .ok_or(GradientQueryError::Missing)?;
    let (actual_camera, entries) = extracted
        .items
        .get(&item.main_entity())
        .ok_or(GradientQueryError::Missing)?;
    if *actual_camera != camera {
        return Err(GradientQueryError::Stale);
    }
    let gradient = entries
        .get(&item.entity())
        .ok_or(GradientQueryError::Missing)?;
    validate_gradient_geometry(gradient)?;
    Ok(GradientGeometry {
        camera: *actual_camera,
        rect: gradient.rect,
        transform: gradient.transform,
        clip: gradient.clip.as_ref(),
    })
}

/// Checks the original preparation when replaying an item into a fresh local view.
///
/// The caller owns this frame's local view and must establish that it was created
/// before `PrepareResources`, belongs to this camera/pass, and has not been retired.
/// This query is not a freshness proof for a reused or arbitrary view. A fresh view's
/// `ViewUniformOffset` is inserted only after the original uniform writer succeeds.
pub fn gradient_readiness(
    world: &World,
    phase: RetainedViewEntity,
    view: Entity,
    item: &TransparentUi,
    camera: Entity,
) -> Result<GradientReadiness, GradientQueryError> {
    gradient_geometry(world, item, camera)?;
    let phases = world
        .get_resource::<ViewSortedRenderPhases<TransparentUi>>()
        .ok_or(GradientQueryError::Missing)?;
    let actual = phases
        .get(&phase)
        .and_then(|phase| phase.items.get(&item.entity))
        .ok_or(GradientQueryError::Stale)?;
    if actual.draw_function != item.draw_function
        || actual.pipeline != item.pipeline
        || actual.batch_range != item.batch_range
        || actual.sort_key != item.sort_key
        || !actual.indexed
        || !item.indexed
    {
        return Err(GradientQueryError::Stale);
    }
    let camera_view = world
        .get::<UiCameraView>(camera)
        .ok_or(GradientQueryError::Missing)?;
    let source_view = world
        .get::<ExtractedView>(camera_view.0)
        .ok_or(GradientQueryError::Missing)?;
    let local_view = world
        .get::<ExtractedView>(view)
        .ok_or(GradientQueryError::Stale)?;
    if view == camera_view.0 || local_view.target_format != source_view.target_format {
        return Err(GradientQueryError::Stale);
    }
    let Some(meta) = world.get_resource::<GradientMeta>() else {
        return Ok(GradientReadiness::Waiting);
    };
    let Some(prepared) = meta.prepared.get(&item.entity) else {
        return Ok(GradientReadiness::Waiting);
    };
    let prepared = prepared.as_ref().map_err(|error| *error)?;
    if prepared.phase != phase
        || prepared.camera != camera
        || prepared.pipeline != item.pipeline
        || prepared.batch_range != item.batch_range
    {
        return Err(GradientQueryError::Stale);
    }
    let (indices, vertices) = match &prepared.output {
        PreparedGradientOutput::Waiting => return Ok(GradientReadiness::Waiting),
        PreparedGradientOutput::NoOp => return Ok(GradientReadiness::NoOp),
        PreparedGradientOutput::Ready { indices, vertices } => (indices, vertices),
    };
    let Some(batch) = world.get::<GradientBatch>(item.entity()) else {
        return Ok(GradientReadiness::Waiting);
    };
    if batch.range != *indices
        || indices.is_empty()
        || vertices.is_empty()
        || indices.end as usize > meta.indices.len()
        || vertices.end as usize > meta.vertices.len()
        || item.batch_range.len() != 1
    {
        return Err(GradientQueryError::Stale);
    }
    if meta.view_bind_group.is_none()
        || meta.vertices.buffer().is_none()
        || meta.indices.buffer().is_none()
        || world.get::<ViewUniformOffset>(view).is_none()
    {
        return Ok(GradientReadiness::Waiting);
    }
    let Some(cache) = world.get_resource::<PipelineCache>() else {
        return Ok(GradientReadiness::Waiting);
    };
    match cache.get_render_pipeline_state(item.pipeline) {
        CachedPipelineState::Queued | CachedPipelineState::Creating(_) => {
            return Ok(GradientReadiness::Waiting);
        }
        CachedPipelineState::Err(_) => return Err(GradientQueryError::Invalid),
        CachedPipelineState::Ok(_) => {}
    }
    let descriptor = cache.get_render_pipeline_descriptor(item.pipeline);
    let Some(fragment) = &descriptor.fragment else {
        return Err(GradientQueryError::Invalid);
    };
    if fragment.targets.len() != 1
        || fragment.targets[0].as_ref().map(|target| target.format)
            != Some(local_view.target_format)
    {
        return Err(GradientQueryError::Stale);
    }
    Ok(GradientReadiness::Ready)
}

// Interpolate implicit stops (where position is `f32::NAN`)
// If the first and last stops are implicit set them to the `min` and `max` values
// so that we always have explicit start and end points to interpolate between.
fn interpolate_color_stops(stops: &mut [(LinearRgba, f32, f32)], min: f32, max: f32) {
    if stops[0].1.is_nan() {
        stops[0].1 = min;
    }
    if stops.last().unwrap().1.is_nan() {
        stops.last_mut().unwrap().1 = max;
    }

    let mut i = 1;

    while i < stops.len() - 1 {
        let point = stops[i].1;
        if point.is_nan() {
            let start = i;
            let mut end = i + 1;
            while end < stops.len() - 1 && stops[end].1.is_nan() {
                end += 1;
            }
            let start_point = stops[start - 1].1;
            let end_point = stops[end].1;
            let steps = end - start;
            let step = (end_point - start_point) / (steps + 1) as f32;
            for j in 0..steps {
                stops[i + j].1 = start_point + step * (j + 1) as f32;
            }
            i = end;
        }
        i += 1;
    }
}

fn compute_color_stops(
    stops: &[ColorStop],
    context: &ValContext,
    length: f32,
    scratch: &mut Vec<(LinearRgba, f32, f32)>,
) -> Vec<(LinearRgba, f32, f32)> {
    let mut extracted_color_stops = vec![];

    // resolve the physical distances of explicit stops and sort them
    scratch.extend(stops.iter().filter_map(|stop| {
        stop.point
            .resolve(context, length)
            .ok()
            .map(|physical_point| (stop.color.to_linear(), physical_point, stop.hint))
    }));
    scratch.sort_by_key(|(_, point, _)| FloatOrd(*point));

    let min = scratch
        .first()
        .map(|(_, min, _)| *min)
        .unwrap_or(0.)
        .min(0.);

    // get the position of the last explicit stop and use the full length of the gradient if no explicit stops
    let max = scratch
        .last()
        .map(|(_, max, _)| *max)
        .unwrap_or(length)
        .max(length);

    let mut sorted_stops_drain = scratch.drain(..);

    // Fill the extracted color stops buffer
    extracted_color_stops.extend(stops.iter().map(|stop| {
        if stop.point == Val::Auto {
            (stop.color.to_linear(), f32::NAN, stop.hint)
        } else {
            sorted_stops_drain.next().unwrap()
        }
    }));

    interpolate_color_stops(&mut extracted_color_stops, min, max);

    extracted_color_stops
}

pub fn extract_gradients(
    mut commands: Commands,
    mut extracted_gradients: ResMut<ExtractedGradients>,
    gradients_query: Extract<
        Query<
            (
                Entity,
                &ComputedNode,
                &ComputedStackIndex,
                &ComputedUiTargetCamera,
                &ComputedUiRenderTargetInfo,
                &UiGlobalTransform,
                &InheritedVisibility,
                Option<&CalculatedClip>,
                AnyOf<(&BackgroundGradient, &BorderGradient)>,
            ),
            Or<(
                Changed<ComputedNode>,
                Changed<ComputedStackIndex>,
                Changed<ComputedUiTargetCamera>,
                Changed<ComputedUiRenderTargetInfo>,
                Changed<UiGlobalTransform>,
                Changed<InheritedVisibility>,
                Changed<CalculatedClip>,
                Changed<BackgroundGradient>,
                Changed<BorderGradient>,
            )>,
        >,
    >,
    unfilitered_gradients_query: Extract<
        Query<(
            Entity,
            &ComputedNode,
            &ComputedStackIndex,
            &ComputedUiTargetCamera,
            &ComputedUiRenderTargetInfo,
            &UiGlobalTransform,
            &InheritedVisibility,
            Option<&CalculatedClip>,
            AnyOf<(&BackgroundGradient, &BorderGradient)>,
        )>,
    >,
    (
        mut removed_computed_node_query,
        mut removed_computed_stack_index_query,
        mut removed_computed_ui_target_camera_query,
        mut removed_computed_ui_render_target_info_query,
        mut removed_ui_global_transform_query,
        mut removed_inherited_visibility_query,
        mut removed_calculated_clip_query,
        mut removed_background_gradient_query,
        mut removed_border_gradient_query,
    ): (
        Extract<RemovedComponents<ComputedNode>>,
        Extract<RemovedComponents<ComputedStackIndex>>,
        Extract<RemovedComponents<ComputedUiTargetCamera>>,
        Extract<RemovedComponents<ComputedUiRenderTargetInfo>>,
        Extract<RemovedComponents<UiGlobalTransform>>,
        Extract<RemovedComponents<InheritedVisibility>>,
        Extract<RemovedComponents<CalculatedClip>>,
        Extract<RemovedComponents<BackgroundGradient>>,
        Extract<RemovedComponents<BorderGradient>>,
    ),
    camera_map: Extract<UiCameraMap>,
    mut nodes_processed_this_frame: Local<MainEntityHashSet>,
) {
    nodes_processed_this_frame.clear();
    let mut camera_mapper = camera_map.get_mapper();
    let mut sorted_stops = vec![];

    for (
        entity,
        uinode,
        stack_index,
        camera,
        target,
        transform,
        inherited_visibility,
        clip,
        (gradient, gradient_border),
    ) in gradients_query.iter().chain(
        removed_calculated_clip_query
            .read()
            .filter_map(|entity| unfilitered_gradients_query.get(entity).ok()),
    ) {
        let main_entity = MainEntity::from(entity);

        // If there were any previous gradients for this entity, despawn them.
        for (render_entity, _) in extracted_gradients
            .items
            .get_mut(&main_entity)
            .iter_mut()
            .flat_map(|(_, gradients)| gradients.drain(..))
        {
            commands.entity(render_entity).despawn();
        }

        let Some(stack_index) = stack_index.get() else {
            continue;
        };

        // Empty nodes have no output, including any previously extracted gradient.
        if !inherited_visibility.get() || uinode.is_empty() {
            continue;
        }

        let Some(extracted_camera_entity) = camera_mapper.map(camera) else {
            continue;
        };
        if let Some((camera_entity, _)) = extracted_gradients.items.get_mut(&main_entity) {
            *camera_entity = extracted_camera_entity;
        }

        let (corner, radius) = extracted_node_corner(uinode);
        let context = ValContext::new(
            target.scale_factor(),
            target.physical_size().as_vec2(),
            uinode.em_size,
            uinode.rem_size,
        );
        for (gradients, node_type) in [
            (gradient.map(|g| &g.0), NodeType::Rect),
            (gradient_border.map(|g| &g.0), NodeType::Border(BORDER_ALL)),
        ]
        .iter()
        .filter_map(|(g, n)| g.map(|g| (g, *n)))
        {
            for gradient in gradients.iter() {
                if gradient.is_empty() {
                    continue;
                }

                nodes_processed_this_frame.insert(main_entity);

                if let Some(color) = gradient.get_single() {
                    // With a single color stop there's no gradient, fill the node with the color
                    let length = compute_gradient_line_length(0.0, uinode.size);
                    let extracted_stops = compute_color_stops(
                        &[
                            ColorStop::new(color, Val::Percent(0.0)),
                            ColorStop::new(color, Val::Percent(100.0)),
                        ],
                        &context,
                        length,
                        &mut sorted_stops,
                    );
                    extracted_gradients
                        .items
                        .entry(main_entity)
                        .or_insert_with(|| (extracted_camera_entity, Default::default()))
                        .1
                        .insert(
                            commands.spawn_empty().id(),
                            ExtractedGradient {
                                corner,
                                stack_index,
                                transform: transform.into(),
                                stops: extracted_stops,
                                rect: Rect {
                                    min: Vec2::ZERO,
                                    max: uinode.size,
                                },
                                clip: clip.cloned(),
                                node_type,
                                border_radius: radius,
                                border: uinode.border,
                                resolved_gradient: ResolvedGradient::Linear { angle: 0.0 },
                                color_space: gradient.get_color_space(),
                            },
                        );
                    continue;
                }
                match gradient {
                    Gradient::Linear(LinearGradient {
                        color_space,
                        angle,
                        stops,
                    }) => {
                        let length = compute_gradient_line_length(*angle, uinode.size);

                        let extracted_stops =
                            compute_color_stops(stops, &context, length, &mut sorted_stops);

                        extracted_gradients
                            .items
                            .entry(main_entity)
                            .or_insert_with(|| (extracted_camera_entity, Default::default()))
                            .1
                            .insert(
                                commands.spawn_empty().id(),
                                ExtractedGradient {
                                    corner,
                                    stack_index,
                                    transform: transform.into(),
                                    stops: extracted_stops,
                                    rect: Rect {
                                        min: Vec2::ZERO,
                                        max: uinode.size,
                                    },
                                    clip: clip.cloned(),
                                    node_type,
                                    border_radius: radius,
                                    border: uinode.border,
                                    resolved_gradient: ResolvedGradient::Linear { angle: *angle },
                                    color_space: *color_space,
                                },
                            );
                    }
                    Gradient::Radial(RadialGradient {
                        color_space,
                        position: center,
                        shape,
                        stops,
                    }) => {
                        let c = center.resolve(&context, uinode.size);

                        let normalized_axes = match *shape {
                            RadialGradientShape::Ellipse(
                                x @ (Val::Px(_) | Val::Percent(_)),
                                y @ (Val::Px(_) | Val::Percent(_)),
                            ) if stops.iter().all(|stop| {
                                matches!(stop.point, Val::Percent(percent) if percent.is_finite() && (0.0..=100.0).contains(&percent))
                            }) => Some([x, y]),
                            _ => None,
                        };
                        let (resolved_gradient, computed_stops) =
                            if let Some(axes) = normalized_axes {
                                match resolve_normalized_radial(
                                    c,
                                    axes,
                                    uinode.size,
                                    target.scale_factor(),
                                    stops,
                                ) {
                                    Ok(resolved) => resolved,
                                    Err(reason) => {
                                        tracing::warn!(
                                            ?entity,
                                            ?reason,
                                            "radial gradient geometry is not representable"
                                        );
                                        (ResolvedGradient::InvalidRadial(reason), Vec::new())
                                    }
                                }
                            } else {
                                let size = shape.resolve(&context, uinode.size, c);
                                let computed_stops =
                                    compute_color_stops(stops, &context, size.x, &mut sorted_stops);
                                (ResolvedGradient::Radial { center: c, size }, computed_stops)
                            };

                        extracted_gradients
                            .items
                            .entry(main_entity)
                            .or_insert_with(|| (extracted_camera_entity, Default::default()))
                            .1
                            .insert(
                                commands.spawn_empty().id(),
                                ExtractedGradient {
                                    corner,
                                    stack_index,
                                    transform: transform.into(),
                                    stops: computed_stops,
                                    rect: Rect {
                                        min: Vec2::ZERO,
                                        max: uinode.size,
                                    },
                                    clip: clip.cloned(),
                                    node_type,
                                    border_radius: radius,
                                    border: uinode.border,
                                    resolved_gradient,
                                    color_space: *color_space,
                                },
                            );
                    }
                    Gradient::Conic(ConicGradient {
                        color_space,
                        start,
                        position: center,
                        stops,
                    }) => {
                        let g_start = center.resolve(&context, uinode.size);

                        // sort the explicit stops
                        sorted_stops.extend(stops.iter().filter_map(|stop| {
                            stop.angle.map(|angle| {
                                (stop.color.to_linear(), angle.clamp(0., TAU), stop.hint)
                            })
                        }));
                        sorted_stops.sort_by_key(|(_, angle, _)| FloatOrd(*angle));
                        let mut sorted_stops_drain = sorted_stops.drain(..);

                        // fill the extracted stops buffer
                        let mut extracted_color_stops: Vec<_> = stops
                            .iter()
                            .map(|stop| {
                                if stop.angle.is_none() {
                                    (stop.color.to_linear(), f32::NAN, stop.hint)
                                } else {
                                    sorted_stops_drain.next().unwrap()
                                }
                            })
                            .collect();

                        interpolate_color_stops(&mut extracted_color_stops, 0., TAU);

                        extracted_gradients
                            .items
                            .entry(main_entity)
                            .or_insert_with(|| (extracted_camera_entity, Default::default()))
                            .1
                            .insert(
                                commands.spawn_empty().id(),
                                ExtractedGradient {
                                    corner,
                                    stack_index,
                                    transform: transform.into(),
                                    stops: extracted_color_stops,
                                    rect: Rect {
                                        min: Vec2::ZERO,
                                        max: uinode.size,
                                    },
                                    clip: clip.cloned(),
                                    node_type,
                                    border_radius: radius,
                                    border: uinode.border,
                                    resolved_gradient: ResolvedGradient::Conic {
                                        start: *start,
                                        center: g_start,
                                    },
                                    color_space: *color_space,
                                },
                            );
                    }
                }
            }
        }
    }

    // Only remove the render-world data if we didn't handle the node above.
    // It's possible that a relevant component was removed and added in the same
    // frame.
    for main_entity in removed_computed_node_query
        .read()
        .chain(removed_computed_stack_index_query.read())
        .chain(removed_computed_ui_target_camera_query.read())
        .chain(removed_computed_ui_render_target_info_query.read())
        .chain(removed_ui_global_transform_query.read())
        .chain(removed_inherited_visibility_query.read())
        .chain(removed_background_gradient_query.read())
        .chain(removed_border_gradient_query.read())
    {
        let main_entity = MainEntity::from(main_entity);
        if nodes_processed_this_frame.contains(&main_entity) {
            continue;
        }
        let Some((_, mut extracted_nodes)) = extracted_gradients.items.remove(&main_entity) else {
            continue;
        };
        for (render_entity, _) in extracted_nodes.drain(..) {
            commands.entity(render_entity).despawn();
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "it's a system that needs a lot of them"
)]
pub fn queue_gradient(
    extracted_gradients: ResMut<ExtractedGradients>,
    gradients_pipeline: Res<GradientPipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<GradientPipeline>>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    render_views: Query<(&UiCameraView, Option<&UiAntiAlias>), With<ExtractedView>>,
    camera_views: Query<&ExtractedView>,
    pipeline_cache: Res<PipelineCache>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
) {
    let draw_function = draw_functions.read().id::<DrawGradientFns>();
    let mut current_camera_entity = Entity::PLACEHOLDER;
    let mut current_phase = None;

    for (main_entity, (extracted_camera_entity, sub_gradients)) in extracted_gradients.items.iter()
    {
        if current_camera_entity != *extracted_camera_entity {
            current_phase = render_views.get(*extracted_camera_entity).ok().and_then(
                |(default_camera_view, ui_anti_alias)| {
                    camera_views
                        .get(default_camera_view.0)
                        .ok()
                        .and_then(|view| {
                            transparent_render_phases
                                .get_mut(&view.retained_view_entity)
                                .map(|transparent_phase| {
                                    (view.target_format, ui_anti_alias, transparent_phase)
                                })
                        })
                },
            );
            current_camera_entity = *extracted_camera_entity;
        }

        let Some((target_format, ui_anti_alias, transparent_phase)) = current_phase.as_mut() else {
            continue;
        };
        for (render_entity, gradient) in sub_gradients.iter() {
            let pipeline = pipelines.specialize(
                &pipeline_cache,
                &gradients_pipeline,
                UiGradientPipelineKey {
                    anti_alias: matches!(ui_anti_alias, None | Some(UiAntiAlias::On)),
                    color_space: gradient.color_space,
                    target_format: *target_format,
                },
            );

            transparent_phase.add_transient(TransparentUi {
                draw_function,
                pipeline,
                entity: (*render_entity, *main_entity),
                sort_key: FloatOrd(
                    gradient.stack_index as f32
                        + match gradient.node_type {
                            NodeType::Rect | NodeType::Inverted => stack_z_offsets::GRADIENT,
                            NodeType::Border(_) => stack_z_offsets::BORDER_GRADIENT,
                        },
                ),
                batch_range: 0..0,
                extra_index: PhaseItemExtraIndex::None,
                indexed: true,
            });
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct UiGradientVertex {
    position: [f32; 3],
    uv: [f32; 2],
    flags: u32,
    radius: [[f32; 4]; 2],
    border: [f32; 4],
    size: [f32; 2],
    point: [f32; 2],
    g_start: [f32; 2],
    g_dir: [f32; 2],
    start_color: [f32; 4],
    start_len: f32,
    end_len: f32,
    end_color: [f32; 4],
    hint: f32,
}

fn convert_color_to_space(color: LinearRgba, space: InterpolationColorSpace) -> [f32; 4] {
    match space {
        InterpolationColorSpace::Oklaba => {
            let oklaba: Oklaba = color.into();
            [oklaba.lightness, oklaba.a, oklaba.b, oklaba.alpha]
        }
        InterpolationColorSpace::Oklcha | InterpolationColorSpace::OklchaLong => {
            let oklcha: Oklcha = color.into();
            [
                oklcha.lightness,
                oklcha.chroma,
                // The shader expects normalized hues
                oklcha.hue / 360.,
                oklcha.alpha,
            ]
        }
        InterpolationColorSpace::Okhsla | InterpolationColorSpace::OkhslaLong => {
            let okhsla: Okhsla = color.into();
            [
                okhsla.hue / 360.,
                okhsla.saturation,
                okhsla.lightness,
                okhsla.alpha,
            ]
        }
        InterpolationColorSpace::Srgba => {
            let srgba: Srgba = color.into();
            [srgba.red, srgba.green, srgba.blue, srgba.alpha]
        }
        InterpolationColorSpace::LinearRgba => color.to_f32_array(),
        InterpolationColorSpace::Hsla | InterpolationColorSpace::HslaLong => {
            let hsla: Hsla = color.into();
            // The shader expects normalized hues
            [hsla.hue / 360., hsla.saturation, hsla.lightness, hsla.alpha]
        }
        InterpolationColorSpace::Hsva | InterpolationColorSpace::HsvaLong => {
            let hsva: Hsva = color.into();
            // The shader expects normalized hues
            [hsva.hue / 360., hsva.saturation, hsva.value, hsva.alpha]
        }
    }
}

fn begin_gradient_preparation(
    meta: &mut GradientMeta,
    extracted: &ExtractedGradients,
    phases: &mut ViewSortedRenderPhases<TransparentUi>,
    draw_function: DrawFunctionId,
) {
    meta.vertices.clear();
    meta.indices.clear();
    meta.view_bind_group = None;
    meta.prepared.clear();
    for (phase, items) in phases.iter_mut() {
        for (key, item) in items.items.iter_mut() {
            if item.draw_function != draw_function {
                continue;
            }
            item.batch_range = 0..0;
            let entry = meta.prepared.entry(item.entity);
            if let Entry::Occupied(mut entry) = entry {
                // A pair is one executable item, even when another phase also refers to it.
                let _ = entry.insert(Err(GradientQueryError::Invalid));
                continue;
            }
            let Entry::Vacant(entry) = entry else {
                unreachable!();
            };
            let prepared = (|| {
                if *key != item.entity || !item.indexed {
                    return Err(GradientQueryError::Stale);
                }
                let (camera, gradients) = extracted
                    .items
                    .get(&item.main_entity())
                    .ok_or(GradientQueryError::Missing)?;
                let gradient = gradients
                    .get(&item.entity())
                    .ok_or(GradientQueryError::Missing)?;
                validate_gradient_geometry(gradient)?;
                Ok(PreparedGradient {
                    phase: *phase,
                    camera: *camera,
                    pipeline: item.pipeline,
                    batch_range: 0..0,
                    output: PreparedGradientOutput::Waiting,
                })
            })();
            entry.insert(prepared);
        }
    }
}

fn gradient_triangles(
    points: impl IntoIterator<Item = Vec2>,
) -> Result<Vec<[u32; 3]>, GradientQueryError> {
    let points: Vec<_> = points.into_iter().collect();
    if points.iter().any(|point| !point.is_finite()) {
        return Err(GradientQueryError::Invalid);
    }
    let mut triangles = Vec::new();
    let Some(first) = points.first() else {
        return Ok(triangles);
    };
    for index in 1..points.len().saturating_sub(1) {
        let second = points[index];
        let third = points[index + 1];
        let a = (
            f64::from(second.x) - f64::from(first.x),
            f64::from(second.y) - f64::from(first.y),
        );
        let b = (
            f64::from(third.x) - f64::from(first.x),
            f64::from(third.y) - f64::from(first.y),
        );
        if a.0 * b.1 - a.1 * b.0 != 0.0 {
            triangles.push([0, index as u32, index as u32 + 1]);
        }
    }
    Ok(triangles)
}

pub fn prepare_gradient(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    mut ui_meta: ResMut<GradientMeta>,
    extracted_gradients: Res<ExtractedGradients>,
    view_uniforms: Res<ViewUniforms>,
    gradients_pipeline: Res<GradientPipeline>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    mut previous_len: Local<usize>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
) {
    let draw_function = draw_functions.read().id::<DrawGradientFns>();
    begin_gradient_preparation(
        &mut ui_meta,
        &extracted_gradients,
        &mut phases,
        draw_function,
    );
    let Some(view_binding) = view_uniforms.uniforms.binding() else {
        return;
    };
    let mut batches: Vec<(Entity, GradientBatch)> = Vec::with_capacity(*previous_len);
    ui_meta.view_bind_group = Some(render_device.create_bind_group(
        "gradient_view_bind_group",
        &pipeline_cache.get_bind_group_layout(&gradients_pipeline.view_layout),
        &BindGroupEntries::single(view_binding),
    ));

    for (phase, ui_phase) in phases.iter_mut() {
        for item_index in 0..ui_phase.items.len() {
            let item = &mut ui_phase.items[item_index];
            let Some(Ok(prepared)) = ui_meta.prepared.get(&item.entity) else {
                continue;
            };
            if item.draw_function != draw_function || prepared.phase != *phase {
                continue;
            }
            let gradient = &extracted_gradients.items[&item.main_entity()].1[&item.entity()];
            let rect_size = gradient.rect.size();
            let corner_points = QUAD_VERTEX_POSITIONS.map(|pos| pos * rect_size);
            let positions = corner_points.map(|pos| gradient.transform.transform_point2(pos));
            if positions.iter().any(|point| !point.is_finite()) {
                ui_meta
                    .prepared
                    .insert(item.entity, Err(GradientQueryError::Invalid));
                continue;
            }
            let uvs = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
            let vertices = clip_polygon(
                gradient.clip.as_ref(),
                &[
                    (positions[0], (uvs[0], corner_points[0])),
                    (positions[1], (uvs[1], corner_points[1])),
                    (positions[2], (uvs[2], corner_points[2])),
                    (positions[3], (uvs[3], corner_points[3])),
                ],
                |a, b, t| (a.0.lerp(b.0, t), a.1.lerp(b.1, t)),
            );
            let triangles = match gradient_triangles(vertices.iter().map(|vertex| vertex.0)) {
                Ok(triangles) => triangles,
                Err(error) => {
                    ui_meta.prepared.insert(item.entity, Err(error));
                    continue;
                }
            };
            if triangles.is_empty() || gradient.stops.is_empty() {
                let prepared = ui_meta
                    .prepared
                    .get_mut(&item.entity)
                    .unwrap()
                    .as_mut()
                    .unwrap();
                prepared.output = PreparedGradientOutput::NoOp;
                continue;
            }
            let mut flags = if let NodeType::Border(borders) = gradient.node_type {
                borders
            } else {
                0
            };
            let border_payload = if gradient.corner == ExtractedCorner::Continuous {
                let (contour_flags, payload) =
                    continuous_node_payload(rect_size, gradient.border_radius, gradient.border);
                flags |= contour_flags;
                payload
            } else {
                [
                    gradient.border.min_inset.x,
                    gradient.border.min_inset.y,
                    gradient.border.max_inset.x,
                    gradient.border.max_inset.y,
                ]
            };
            let (g_start, g_dir, g_flags) = match gradient.resolved_gradient {
                ResolvedGradient::Linear { angle } => {
                    let (origin, direction) = linear_gradient_origin(angle, rect_size);
                    (origin, direction, 0)
                }
                ResolvedGradient::Conic { center, start } => (
                    center.into(),
                    conic_start_direction(start),
                    shader_flags::CONIC,
                ),
                ResolvedGradient::Radial { center, size } => (
                    center.into(),
                    Vec2::splat(if size.y != 0. { size.x / size.y } else { 1. }).into(),
                    shader_flags::RADIAL,
                ),
                ResolvedGradient::RadialNormalized { center, radii } => (
                    center.into(),
                    radii.into(),
                    shader_flags::RADIAL | NORMALIZED_RADIAL,
                ),
                ResolvedGradient::InvalidRadial(_) => {
                    unreachable!("invalid radial items have no batch")
                }
            };
            flags |= g_flags;
            let index_start = ui_meta.indices.len() as u32;
            let vertex_start = ui_meta.vertices.len() as u32;
            for_each_gradient_segment(&gradient.stops, |start_stop, end_stop, fill_flags| {
                let start_color = convert_color_to_space(start_stop.0, gradient.color_space);
                let end_color = convert_color_to_space(end_stop.0, gradient.color_space);
                let stop_flags = flags | fill_flags;
                let vertex_offset = ui_meta.vertices.len() as u32;
                for &(position, (uv, point)) in &vertices {
                    ui_meta.vertices.push(UiGradientVertex {
                        position: position.extend(0.).into(),
                        uv: uv.into(),
                        flags: stop_flags,
                        radius: gradient.border_radius.into(),
                        border: border_payload,
                        size: rect_size.xy().into(),
                        g_start,
                        g_dir,
                        point: point.into(),
                        start_color,
                        start_len: start_stop.1,
                        end_len: end_stop.1,
                        end_color,
                        hint: start_stop.2,
                    });
                }
                for triangle in &triangles {
                    for index in triangle {
                        ui_meta.indices.push(vertex_offset + index);
                    }
                }
            });
            let indices = index_start..ui_meta.indices.len() as u32;
            let vertices = vertex_start..ui_meta.vertices.len() as u32;
            let prepared = ui_meta
                .prepared
                .get_mut(&item.entity)
                .unwrap()
                .as_mut()
                .unwrap();
            if indices.is_empty() {
                prepared.output = PreparedGradientOutput::NoOp;
                continue;
            }
            item.batch_range = item_index as u32..item_index as u32 + 1;
            prepared.batch_range = item.batch_range.clone();
            prepared.output = PreparedGradientOutput::Ready {
                indices: indices.clone(),
                vertices,
            };
            batches.push((item.entity(), GradientBatch { range: indices }));
        }
    }
    ui_meta.vertices.write_buffer(&render_device, &render_queue);
    ui_meta.indices.write_buffer(&render_device, &render_queue);
    *previous_len = batches.len();
    commands.try_insert_batch(batches);
}

pub type DrawGradientFns = (SetItemPipeline, SetGradientViewBindGroup<0>, DrawGradient);

pub struct SetGradientViewBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetGradientViewBindGroup<I> {
    type Param = SRes<GradientMeta>;
    type ViewQuery = Read<ViewUniformOffset>;
    type ItemQuery = ();

    fn render<'w>(
        _item: &P,
        view_uniform: &'w ViewUniformOffset,
        _entity: Option<()>,
        ui_meta: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(view_bind_group) = ui_meta.into_inner().view_bind_group.as_ref() else {
            return RenderCommandResult::Failure("view_bind_group not available");
        };
        pass.set_bind_group(I, view_bind_group, &[view_uniform.offset]);
        RenderCommandResult::Success
    }
}

pub struct DrawGradient;
impl<P: PhaseItem> RenderCommand<P> for DrawGradient {
    type Param = SRes<GradientMeta>;
    type ViewQuery = ();
    type ItemQuery = Read<GradientBatch>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w GradientBatch>,
        ui_meta: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(batch) = batch else {
            return RenderCommandResult::Skip;
        };
        let ui_meta = ui_meta.into_inner();
        let Some(vertices) = ui_meta.vertices.buffer() else {
            return RenderCommandResult::Failure("missing vertices to draw ui");
        };
        let Some(indices) = ui_meta.indices.buffer() else {
            return RenderCommandResult::Failure("missing indices to draw ui");
        };

        // Store the vertices
        pass.set_vertex_buffer(0, vertices.slice(..));
        // Define how to "connect" the vertices
        pass.set_index_buffer(indices.slice(..), IndexFormat::Uint32);
        // Draw the vertices
        pass.draw_indexed(batch.range.clone(), 0, 0..1);
        RenderCommandResult::Success
    }
}

#[cfg(test)]
mod tests;
