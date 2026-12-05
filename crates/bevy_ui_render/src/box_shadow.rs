//! Box shadows rendering

use core::{hash::Hash, ops::Range};

use bevy_app::prelude::*;
use bevy_asset::*;
use bevy_camera::visibility::InheritedVisibility;
use bevy_color::{Alpha, ColorToComponents, LinearRgba};
use bevy_ecs::entity::EntityIndexMap;
use bevy_ecs::prelude::*;
use bevy_ecs::{
    prelude::Component,
    system::{
        lifetimeless::{Read, SRes},
        *,
    },
};
use bevy_math::{vec2, Affine2, FloatOrd, Vec2};
use bevy_mesh::VertexBufferLayout;
use bevy_render::sync_world::{MainEntity, MainEntityHashMap, MainEntityHashSet};
use bevy_render::{
    render_phase::*,
    render_resource::{binding_types::uniform_buffer, *},
    renderer::{RenderDevice, RenderQueue},
    view::*,
    Extract, ExtractSchedule, Render, RenderSystems,
};
use bevy_render::{GpuResourceAppExt, RenderApp, RenderStartup};
use bevy_shader::{Shader, ShaderDefVal};
use bevy_ui::{
    canonical_continuous_reaches, continuous_box_has_interior, continuous_box_metrics,
    continuous_root_reaches, inset_continuous_reaches, BoxShadow, CalculatedClip, ComputedNode,
    ComputedStackIndex, ComputedUiRenderTargetInfo, ComputedUiTargetCamera, CornerShape,
    ResolvedBorderRadius, UiGlobalTransform, Val, ValContext,
};
use bevy_utils::default;
use bytemuck::{Pod, Zeroable};

use crate::{
    clipping::clip_polygon, extracted_node_corner, shader_flags, BoxShadowSamples, ExtractedCorner,
    RenderUiSystems, TransparentUi, UiCameraMap,
};

use super::{stack_z_offsets, UiCameraView, QUAD_VERTEX_POSITIONS};

/// A plugin that enables the rendering of box shadows.
pub struct BoxShadowPlugin;

impl Plugin for BoxShadowPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "box_shadow.wesl");

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .add_render_command::<TransparentUi, DrawBoxShadows>()
                .init_resource::<ExtractedBoxShadows>()
                .init_gpu_resource::<BoxShadowMeta>()
                .init_gpu_resource::<SpecializedRenderPipelines<BoxShadowPipeline>>()
                .add_systems(RenderStartup, init_box_shadow_pipeline)
                .add_systems(
                    ExtractSchedule,
                    extract_shadows.in_set(RenderUiSystems::ExtractBoxShadows),
                )
                .add_systems(
                    Render,
                    (
                        queue_shadows.in_set(RenderSystems::Queue),
                        prepare_shadows.in_set(RenderSystems::PrepareBindGroups),
                    ),
                );
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BoxShadowVertex {
    position: [f32; 3],
    uvs: [f32; 2],
    vertex_color: [f32; 4],
    size: [f32; 2],
    radius: [[f32; 4]; 2],
    blur: f32,
    bounds: [f32; 2],
    flags: u32,
    hole_center_size: [f32; 4],
    hole_radius: [[f32; 4]; 2],
}

#[derive(Component)]
pub struct UiShadowsBatch {
    pub range: Range<u32>,
    pub camera: Entity,
}

/// Contains the vertices and bind groups to be sent to the GPU
#[derive(Resource)]
pub struct BoxShadowMeta {
    vertices: RawBufferVec<BoxShadowVertex>,
    indices: RawBufferVec<u32>,
    view_bind_group: Option<BindGroup>,
}

impl Default for BoxShadowMeta {
    fn default() -> Self {
        Self {
            vertices: RawBufferVec::new(BufferUsages::VERTEX),
            indices: RawBufferVec::new(BufferUsages::INDEX),
            view_bind_group: None,
        }
    }
}

#[derive(Resource)]
pub struct BoxShadowPipeline {
    pub view_layout: BindGroupLayoutDescriptor,
    pub shader: Handle<Shader>,
}

pub fn init_box_shadow_pipeline(mut commands: Commands, asset_server: Res<AssetServer>) {
    let view_layout = BindGroupLayoutDescriptor::new(
        "box_shadow_view_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::VERTEX_FRAGMENT,
            uniform_buffer::<ViewUniform>(true),
        ),
    );

    commands.insert_resource(BoxShadowPipeline {
        view_layout,
        shader: load_embedded_asset!(asset_server.as_ref(), "box_shadow.wesl"),
    });
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub struct BoxShadowPipelineKey {
    pub target_format: TextureFormat,
    /// Number of samples, a higher value results in better quality shadows.
    pub samples: u32,
}

impl SpecializedRenderPipeline for BoxShadowPipeline {
    type Key = BoxShadowPipelineKey;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        let vertex_layout = VertexBufferLayout::from_vertex_formats(
            VertexStepMode::Vertex,
            vec![
                // position
                VertexFormat::Float32x3,
                // uv
                VertexFormat::Float32x2,
                // color
                VertexFormat::Float32x4,
                // target rect size
                VertexFormat::Float32x2,
                // corner radius x values (top left, top right, bottom right, bottom left)
                VertexFormat::Float32x4,
                // corner radius y values (top left, top right, bottom right, bottom left)
                VertexFormat::Float32x4,
                // blur radius
                VertexFormat::Float32,
                // outer size
                VertexFormat::Float32x2,
                // shadow mode and empty hole
                VertexFormat::Uint32,
                // hole center and size
                VertexFormat::Float32x4,
                // hole radius x and y values
                VertexFormat::Float32x4,
                VertexFormat::Float32x4,
            ],
        );
        let shader_defs = vec![ShaderDefVal::UInt("SHADOW_SAMPLES".into(), key.samples)];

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
            label: Some("box_shadow_pipeline".into()),
            ..default()
        }
    }
}

/// The actual native shadow mode. Invalid inset geometry remains observable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoxShadowKind {
    /// The original outer-shadow geometry and shader.
    Outer,
    /// Padding-box coverage minus this hole; absence means a truly empty hole.
    Inset {
        /// The prepared hole, or none when the hole has no area.
        hole: Option<InsetHole>,
    },
    /// A visible inset could not be represented by the native geometry or shader.
    InvalidInset,
}

/// Shader inputs for an inset hole, constructed only by native extraction.
/// Positive-blur inputs are normalized by the effective sigma; hard-edge inputs
/// remain in padding-box-local physical coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InsetHole {
    center: Vec2,
    size: Vec2,
    radius: ResolvedBorderRadius,
}

#[derive(Debug)]
struct InsetGeometry {
    transform: Affine2,
    size: Vec2,
    radius: ResolvedBorderRadius,
    blur: f32,
    hole: Option<InsetHole>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InsetGeometryError {
    NonFinite,
    Unrepresentable,
}

fn inset_finite(value: f64) -> Result<f32, InsetGeometryError> {
    let value = value as f32;
    value
        .is_finite()
        .then_some(value)
        .ok_or(InsetGeometryError::Unrepresentable)
}

fn inset_length(value: Val, context: &ValContext, basis: f32) -> Result<f64, InsetGeometryError> {
    // Keep the original units, but do the inset geometry arithmetic before
    // narrowing so a physical product cannot silently overflow or cancel.
    let length = match value {
        Val::Px(value) => f64::from(value) * f64::from(context.scale_factor),
        Val::Percent(value) => f64::from(value) * f64::from(basis) / 100.0,
        Val::Vw(value) => f64::from(value) * f64::from(context.physical_size.x) / 100.0,
        Val::Vh(value) => f64::from(value) * f64::from(context.physical_size.y) / 100.0,
        Val::VMin(value) => {
            f64::from(value) * f64::from(context.physical_size.min_element()) / 100.0
        }
        Val::VMax(value) => {
            f64::from(value) * f64::from(context.physical_size.max_element()) / 100.0
        }
        Val::Em(value) => {
            f64::from(value) * f64::from(context.em_size) * f64::from(context.scale_factor)
        }
        Val::Rem(value) => {
            f64::from(value) * f64::from(context.rem_size) * f64::from(context.scale_factor)
        }
        Val::Calc { calc, scalar } => f64::from(calc.resolve(context, basis).0) * f64::from(scalar),
        _ => 0.0,
    };
    length
        .is_finite()
        .then_some(length)
        .ok_or(InsetGeometryError::NonFinite)
}

fn inset_size(size: [f64; 2]) -> Result<Vec2, InsetGeometryError> {
    let size = Vec2::new(inset_finite(size[0])?, inset_finite(size[1])?);
    if size
        .to_array()
        .into_iter()
        .all(|axis| axis > 0.0 && (axis * 0.5).is_normal())
    {
        Ok(size)
    } else {
        Err(InsetGeometryError::Unrepresentable)
    }
}

fn inset_radii(
    radii: [[f64; 2]; 4],
    size: [f64; 2],
    divisor: f64,
) -> Result<ResolvedBorderRadius, InsetGeometryError> {
    let mut result = [Vec2::ZERO; 4];
    for (index, radius) in radii.into_iter().enumerate() {
        let radius = [
            radius[0].clamp(0.0, size[0] * 0.5),
            radius[1].clamp(0.0, size[1] * 0.5),
        ];
        if radius[0] == 0.0 || radius[1] == 0.0 {
            continue;
        }
        result[index] = Vec2::new(
            inset_finite(radius[0] / divisor)?,
            inset_finite(radius[1] / divisor)?,
        );
        if !result[index]
            .to_array()
            .into_iter()
            .all(|axis| axis.is_normal() && axis > 0.0)
        {
            return Err(InsetGeometryError::Unrepresentable);
        }
    }
    Ok(ResolvedBorderRadius {
        top_left: result[0],
        top_right: result[1],
        bottom_right: result[2],
        bottom_left: result[3],
    })
}

fn inset_aa_domain(
    padding_size: Vec2,
    center: Vec2,
    size: Vec2,
    radius: ResolvedBorderRadius,
) -> Result<(), InsetGeometryError> {
    // Preserve the shared SDF exactly. Only its selected ellipse branch must
    // support reciprocal squared radii and the actual derivative arithmetic.
    let lower = -0.5 * padding_size - center;
    let upper = 0.5 * padding_size - center;
    if !lower.is_finite() || !upper.is_finite() {
        return Err(InsetGeometryError::Unrepresentable);
    }
    for (corner, positive) in [
        (radius.top_left, [false, false]),
        (radius.top_right, [true, false]),
        (radius.bottom_right, [true, true]),
        (radius.bottom_left, [false, true]),
    ] {
        if corner == Vec2::ZERO {
            continue;
        }
        let mut q_min = Vec2::ZERO;
        let mut q_max = Vec2::ZERO;
        let mut uses_ellipse = true;
        for axis in 0..2 {
            let (near, far) = if positive[axis] {
                (lower[axis].max(0.0), upper[axis])
            } else {
                (-upper[axis].min(0.0), -lower[axis])
            };
            // This corner's quadrant does not intersect the actual padding box.
            if far < 0.0 {
                uses_ellipse = false;
                break;
            }
            q_max[axis] = (far - 0.5 * size[axis]) + corner[axis];
            if !q_max[axis].is_finite() {
                return Err(InsetGeometryError::Unrepresentable);
            }
            if q_max[axis] <= 0.0 {
                uses_ellipse = false;
                break;
            }
            let low = (near - 0.5 * size[axis]) + corner[axis];
            // q is an f32 addition to radius. If its interval crosses zero,
            // the next f32 below radius bounds the smallest positive result.
            q_min[axis] = if low > 0.0 {
                low
            } else {
                corner[axis] - corner[axis].next_down()
            };
        }
        if !uses_ellipse {
            continue;
        }
        let square = corner * corner;
        let inv_square = Vec2::ONE / square;
        if !square.to_array().into_iter().all(f32::is_normal)
            || !inv_square.to_array().into_iter().all(f32::is_normal)
        {
            return Err(InsetGeometryError::Unrepresentable);
        }
        let p_r = q_max * inv_square;
        let d_g = 2.0 * p_r;
        let min_d_g = 2.0 * q_min * inv_square;
        if !p_r.is_finite()
            || !q_max.dot(p_r).is_finite()
            || !d_g.is_finite()
            || !d_g.dot(d_g).is_finite()
            || !min_d_g.dot(min_d_g).is_normal()
        {
            return Err(InsetGeometryError::Unrepresentable);
        }
    }
    Ok(())
}

fn inset_continuous_radii(
    radii: [[f64; 2]; 4],
    size: Vec2,
    divisor: f64,
) -> Result<ResolvedBorderRadius, InsetGeometryError> {
    let mut result = [Vec2::ZERO; 4];
    for (index, radius) in radii.into_iter().enumerate() {
        if radius[0] <= 0.0 || radius[1] <= 0.0 {
            continue;
        }
        result[index] = Vec2::new(
            inset_finite(radius[0] / divisor)?,
            inset_finite(radius[1] / divisor)?,
        );
        if result[index].cmple(Vec2::ZERO).any() {
            return Err(InsetGeometryError::Unrepresentable);
        }
    }
    Ok(canonical_continuous_reaches(
        size,
        ResolvedBorderRadius {
            top_left: result[0],
            top_right: result[1],
            bottom_right: result[2],
            bottom_left: result[3],
        },
    ))
}

fn resolve_inset_shadow(
    node: &ComputedNode,
    style: &bevy_ui::ShadowStyle,
    target: &ComputedUiRenderTargetInfo,
    transform: Affine2,
) -> Result<Option<InsetGeometry>, InsetGeometryError> {
    let continuous = node.corner_shape() == CornerShape::Continuous;
    let padding = node.padding_box();
    let border = node.border();
    let radii = [
        node.border_radius.top_left,
        node.border_radius.top_right,
        node.border_radius.bottom_right,
        node.border_radius.bottom_left,
    ];
    if !padding.min.is_finite()
        || !padding.max.is_finite()
        || !border.min_inset.is_finite()
        || !border.max_inset.is_finite()
        || border.min_inset.cmplt(Vec2::ZERO).any()
        || border.max_inset.cmplt(Vec2::ZERO).any()
        || !transform.is_finite()
        || !target.scale_factor().is_finite()
        || target.scale_factor() <= 0.0
        || radii
            .iter()
            .any(|r| !r.is_finite() || r.cmplt(Vec2::ZERO).any())
    {
        return Err(InsetGeometryError::NonFinite);
    }
    let physical_size = [
        f64::from(padding.max.x) - f64::from(padding.min.x),
        f64::from(padding.max.y) - f64::from(padding.min.y),
    ];
    if physical_size.into_iter().any(|axis| axis <= 0.0) {
        return Ok(None);
    }
    let (center, size) = if continuous {
        let (center, size) = continuous_box_metrics(padding);
        if !center.is_finite() || !size.is_finite() {
            return Err(InsetGeometryError::Unrepresentable);
        }
        (center, size)
    } else {
        (
            Vec2::new(
                inset_finite((f64::from(padding.min.x) + f64::from(padding.max.x)) * 0.5)?,
                inset_finite((f64::from(padding.min.y) + f64::from(padding.max.y)) * 0.5)?,
            ),
            Vec2::new(
                inset_finite(physical_size[0])?,
                inset_finite(physical_size[1])?,
            ),
        )
    };
    let transform = transform * Affine2::from_translation(center);
    if !transform.is_finite()
        || QUAD_VERTEX_POSITIONS
            .iter()
            .any(|point| !transform.transform_point2(*point * size).is_finite())
    {
        return Err(InsetGeometryError::Unrepresentable);
    }
    let context = ValContext::new(
        target.scale_factor(),
        target.physical_size().as_vec2(),
        node.em_size,
        node.rem_size,
    );
    let spread = inset_length(style.spread_radius, &context, node.size().x)?;
    let offset = [
        inset_length(style.x_offset, &context, node.size().x)?,
        inset_length(style.y_offset, &context, node.size().y)?,
    ];
    let blur = inset_length(style.blur_radius, &context, node.size().x)?;
    if blur < 0.0 {
        return Err(InsetGeometryError::Unrepresentable);
    }
    // No item with a real paint bound but no drawable range reaches GO/UB.
    if blur == 0.0 && spread == 0.0 && offset == [0.0; 2] {
        return Ok(None);
    }
    let size = inset_size(physical_size)?;
    let padding_radius = if continuous {
        inset_continuous_reaches(
            node.size(),
            continuous_root_reaches(node.size(), node.border_radius()),
            center,
            size,
        )
    } else {
        crate::shrink_border_radius(node.border_radius, border, size)
    };
    let corners = [
        padding_radius.top_left,
        padding_radius.top_right,
        padding_radius.bottom_right,
        padding_radius.bottom_left,
    ];
    let padding_radii = corners.map(|radius| [f64::from(radius.x), f64::from(radius.y)]);
    let radius = if continuous {
        padding_radius
    } else {
        let radius = inset_radii(padding_radii, physical_size, 1.0)?;
        inset_aa_domain(size, Vec2::ZERO, size, radius)?;
        radius
    };
    let hole_size = [
        physical_size[0] - 2.0 * spread,
        physical_size[1] - 2.0 * spread,
    ];
    if hole_size.into_iter().any(|axis| !axis.is_finite()) {
        return Err(InsetGeometryError::NonFinite);
    }
    if hole_size.into_iter().any(|axis| axis <= 0.0) {
        return Ok(Some(InsetGeometry {
            transform,
            size,
            radius,
            blur: 0.0,
            hole: None,
        }));
    }
    let sigma = if blur == 0.0 { 1.0 } else { blur.max(0.01) };
    let blur = if blur == 0.0 {
        0.0
    } else {
        inset_finite(sigma)?
    };
    let hole = {
        let hole_radii = core::array::from_fn(|i| {
            // A square padding corner stays square even when the hole expands.
            if padding_radii[i][0] == 0.0 || padding_radii[i][1] == 0.0 {
                [0.0; 2]
            } else {
                [padding_radii[i][0] - spread, padding_radii[i][1] - spread]
            }
        });
        let normalized_size = inset_size([hole_size[0] / sigma, hole_size[1] / sigma])?;
        let hole = InsetHole {
            center: Vec2::new(
                inset_finite(offset[0] / sigma)?,
                inset_finite(offset[1] / sigma)?,
            ),
            size: normalized_size,
            radius: if continuous {
                inset_continuous_radii(hole_radii, normalized_size, sigma)?
            } else {
                inset_radii(hole_radii, hole_size, sigma)?
            },
        };
        if blur == 0.0 && !continuous {
            inset_aa_domain(size, hole.center, hole.size, hole.radius)?;
        }
        for axis in 0..2 {
            // Check the operations actually performed over the current P extent:
            // point/sigma - center, its H boundaries, and the [-3,3] integration row.
            let extent = f64::from(size[axis]) * 0.5 / sigma;
            inset_finite(extent)?;
            let center = f64::from(hole.center[axis]);
            let half = f64::from(hole.size[axis]) * 0.5;
            for point in [-extent, extent] {
                let relative = f64::from(inset_finite(point - center)?);
                inset_finite(relative - half)?;
                inset_finite(relative + half)?;
                if blur > 0.0 {
                    inset_finite(relative - 3.0)?;
                    inset_finite(relative + 3.0)?;
                }
            }
        }
        Some(hole)
    };
    Ok(Some(InsetGeometry {
        transform,
        size,
        radius,
        blur,
        hole,
    }))
}

/// Description of a shadow to be sorted and queued for rendering
pub struct ExtractedBoxShadow {
    pub corner: ExtractedCorner,
    pub kind: BoxShadowKind,
    pub stack_index: u32,
    pub transform: Affine2,
    pub bounds: Vec2,
    pub clip: Option<CalculatedClip>,
    pub color: LinearRgba,
    pub radius: ResolvedBorderRadius,
    pub blur_radius: f32,
    pub size: Vec2,
}

/// List of extracted shadows to be sorted and queued for rendering
#[derive(Resource, Default)]
pub struct ExtractedBoxShadows {
    /// The list of box shadows grouped by their main-world entity, along with
    /// each group's target camera entity.
    ///
    /// This is a two-level data structure so that we can quickly remove all box
    /// shadows associated with a main-world entity when it changes.
    pub box_shadows: MainEntityHashMap<(Entity, EntityIndexMap<ExtractedBoxShadow>)>,
}

pub fn extract_shadows(
    mut commands: Commands,
    mut extracted_box_shadows: ResMut<ExtractedBoxShadows>,
    box_shadow_query: Extract<
        Query<
            (
                Entity,
                &ComputedNode,
                &ComputedStackIndex,
                &UiGlobalTransform,
                &InheritedVisibility,
                &BoxShadow,
                Option<&CalculatedClip>,
                &ComputedUiTargetCamera,
                &ComputedUiRenderTargetInfo,
            ),
            Or<(
                Changed<ComputedNode>,
                Changed<ComputedStackIndex>,
                Changed<UiGlobalTransform>,
                Changed<InheritedVisibility>,
                Changed<BoxShadow>,
                Changed<CalculatedClip>,
                Changed<ComputedUiTargetCamera>,
                Changed<ComputedUiRenderTargetInfo>,
            )>,
        >,
    >,
    unfiltered_box_shadow_query: Extract<
        Query<(
            Entity,
            &ComputedNode,
            &ComputedStackIndex,
            &UiGlobalTransform,
            &InheritedVisibility,
            &BoxShadow,
            Option<&CalculatedClip>,
            &ComputedUiTargetCamera,
            &ComputedUiRenderTargetInfo,
        )>,
    >,
    camera_map: Extract<UiCameraMap>,
    (
        mut removed_computed_node_query,
        mut removed_computed_stack_index_query,
        mut removed_ui_global_transform_query,
        mut removed_inherited_visibility_query,
        mut removed_box_shadow_query,
        mut removed_calculated_clip_query,
        mut removed_computed_ui_target_camera_query,
        mut removed_computed_ui_render_target_info_query,
    ): (
        Extract<RemovedComponents<ComputedNode>>,
        Extract<RemovedComponents<ComputedStackIndex>>,
        Extract<RemovedComponents<UiGlobalTransform>>,
        Extract<RemovedComponents<InheritedVisibility>>,
        Extract<RemovedComponents<BoxShadow>>,
        Extract<RemovedComponents<CalculatedClip>>,
        Extract<RemovedComponents<ComputedUiTargetCamera>>,
        Extract<RemovedComponents<ComputedUiRenderTargetInfo>>,
    ),
    mut nodes_processed_this_frame: Local<MainEntityHashSet>,
) {
    nodes_processed_this_frame.clear();

    let mut mapping = camera_map.get_mapper();

    for (entity, uinode, stack_index, transform, visibility, box_shadow, clip, camera, target) in
        box_shadow_query.iter().chain(
            removed_calculated_clip_query
                .read()
                .filter_map(|entity| unfiltered_box_shadow_query.get(entity).ok()),
        )
    {
        let main_entity = MainEntity::from(entity);

        // If there were any previous box shadows for this entity, despawn them.
        for (render_entity, _) in extracted_box_shadows
            .box_shadows
            .get_mut(&main_entity)
            .iter_mut()
            .flat_map(|(_, shadows)| shadows.drain(..))
        {
            commands.entity(render_entity).despawn();
        }

        let Some(stack_index) = stack_index.get() else {
            continue;
        };

        // Skip if no visible shadows
        if !visibility.get() || box_shadow.is_empty() || uinode.is_empty() {
            continue;
        }

        let Some(extracted_camera_entity) = mapping.map(camera) else {
            continue;
        };
        if let Some((camera_entity, _)) = extracted_box_shadows.box_shadows.get_mut(&main_entity) {
            *camera_entity = extracted_camera_entity;
        }

        let ui_physical_viewport_size = target.physical_size().as_vec2();
        let scale_factor = target.scale_factor();

        let (corner, root_radius) = extracted_node_corner(uinode);
        for drop_shadow in box_shadow.iter() {
            if drop_shadow.color.is_fully_transparent() {
                continue;
            }

            if drop_shadow.inset {
                let transform = Affine2::from(transform);
                let resolved = resolve_inset_shadow(uinode, drop_shadow, target, transform);
                let inset = match resolved {
                    Ok(None) => continue,
                    Ok(Some(geometry)) => ExtractedBoxShadow {
                        corner,
                        kind: BoxShadowKind::Inset {
                            hole: geometry.hole,
                        },
                        stack_index,
                        transform: geometry.transform,
                        bounds: geometry.size,
                        clip: clip.cloned(),
                        color: drop_shadow.color.into(),
                        radius: geometry.radius,
                        blur_radius: geometry.blur,
                        size: geometry.size,
                    },
                    Err(reason) => {
                        tracing::warn!(
                            ?entity,
                            ?reason,
                            "inset shadow geometry is not representable"
                        );
                        ExtractedBoxShadow {
                            corner,
                            kind: BoxShadowKind::InvalidInset,
                            stack_index,
                            transform,
                            bounds: uinode.size(),
                            clip: clip.cloned(),
                            color: drop_shadow.color.into(),
                            radius: uinode.border_radius,
                            blur_radius: 0.0,
                            size: uinode.size(),
                        }
                    }
                };
                nodes_processed_this_frame.insert(main_entity);
                extracted_box_shadows
                    .box_shadows
                    .entry(main_entity)
                    .or_insert_with(|| (extracted_camera_entity, Default::default()))
                    .1
                    .insert(commands.spawn_empty().id(), inset);
                continue;
            }

            let resolve_val = |val: Val, base, scale_factor| {
                val.resolve(
                    &ValContext {
                        scale_factor,
                        physical_size: ui_physical_viewport_size,
                        em_size: uinode.em_size.0,
                        rem_size: uinode.rem_size.0,
                    },
                    base,
                )
                .unwrap_or(0.)
            };

            let spread_x = resolve_val(drop_shadow.spread_radius, uinode.size().x, scale_factor);
            let spread_ratio = (spread_x + uinode.size().x) / uinode.size().x;

            let spread = vec2(spread_x, uinode.size().y * spread_ratio - uinode.size().y);

            let blur_radius = resolve_val(drop_shadow.blur_radius, uinode.size().x, scale_factor);
            let offset = vec2(
                resolve_val(drop_shadow.x_offset, uinode.size().x, scale_factor),
                resolve_val(drop_shadow.y_offset, uinode.size().y, scale_factor),
            );

            let shadow_size = uinode.size() + spread;
            if shadow_size.cmple(Vec2::ZERO).any() {
                continue;
            }

            nodes_processed_this_frame.insert(main_entity);

            let radius = ResolvedBorderRadius {
                top_left: root_radius.top_left * spread_ratio,
                top_right: root_radius.top_right * spread_ratio,
                bottom_left: root_radius.bottom_left * spread_ratio,
                bottom_right: root_radius.bottom_right * spread_ratio,
            };
            let radius = if corner == ExtractedCorner::Continuous {
                canonical_continuous_reaches(shadow_size, radius)
            } else {
                radius
            };

            extracted_box_shadows
                .box_shadows
                .entry(main_entity)
                .or_insert_with(|| (extracted_camera_entity, Default::default()))
                .1
                .insert(
                    commands.spawn_empty().id(),
                    ExtractedBoxShadow {
                        corner,
                        kind: BoxShadowKind::Outer,
                        stack_index,
                        transform: Affine2::from(transform) * Affine2::from_translation(offset),
                        color: drop_shadow.color.into(),
                        bounds: shadow_size + 6. * blur_radius,
                        clip: clip.cloned(),
                        radius,
                        blur_radius,
                        size: shadow_size,
                    },
                );
        }
    }

    // Only remove the render-world data if we didn't handle the node above.
    // It's possible that a relevant component was removed and added in the same
    // frame.
    for main_entity in removed_computed_node_query
        .read()
        .chain(removed_computed_stack_index_query.read())
        .chain(removed_ui_global_transform_query.read())
        .chain(removed_inherited_visibility_query.read())
        .chain(removed_box_shadow_query.read())
        .chain(removed_computed_ui_target_camera_query.read())
        .chain(removed_computed_ui_render_target_info_query.read())
    {
        let main_entity = MainEntity::from(main_entity);
        if nodes_processed_this_frame.contains(&main_entity) {
            continue;
        }
        let Some((_, mut extracted_nodes)) = extracted_box_shadows.box_shadows.remove(&main_entity)
        else {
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
pub fn queue_shadows(
    extracted_box_shadows: ResMut<ExtractedBoxShadows>,
    box_shadow_pipeline: Res<BoxShadowPipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<BoxShadowPipeline>>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    render_views: Query<(&UiCameraView, Option<&BoxShadowSamples>), With<ExtractedView>>,
    camera_views: Query<&ExtractedView>,
    pipeline_cache: Res<PipelineCache>,
    draw_functions: Res<DrawFunctions<TransparentUi>>,
) {
    let draw_function = draw_functions.read().id::<DrawBoxShadows>();
    let mut current_camera_entity = Entity::PLACEHOLDER;
    let mut current_phase = None;

    for (main_entity, (extracted_camera_entity, extracted_sub_shadows)) in
        extracted_box_shadows.box_shadows.iter()
    {
        if current_camera_entity != *extracted_camera_entity {
            current_phase = render_views.get(*extracted_camera_entity).ok().and_then(
                |(default_camera_view, shadow_samples)| {
                    camera_views
                        .get(default_camera_view.0)
                        .ok()
                        .and_then(|view| {
                            transparent_render_phases
                                .get_mut(&view.retained_view_entity)
                                .map(|transparent_phase| {
                                    let pipeline = pipelines.specialize(
                                        &pipeline_cache,
                                        &box_shadow_pipeline,
                                        BoxShadowPipelineKey {
                                            target_format: view.target_format,
                                            samples: shadow_samples.copied().unwrap_or_default().0,
                                        },
                                    );
                                    (pipeline, transparent_phase)
                                })
                        })
                },
            );
            current_camera_entity = *extracted_camera_entity;
        }

        let Some((pipeline, transparent_phase)) = current_phase.as_mut() else {
            continue;
        };
        for (entity, extracted_shadow) in extracted_sub_shadows.iter() {
            transparent_phase.add_transient(TransparentUi {
                draw_function,
                pipeline: *pipeline,
                entity: (*entity, *main_entity),
                sort_key: FloatOrd(
                    extracted_shadow.stack_index as f32
                        + match extracted_shadow.kind {
                            BoxShadowKind::Outer => stack_z_offsets::BOX_SHADOW,
                            BoxShadowKind::Inset { .. } | BoxShadowKind::InvalidInset => {
                                stack_z_offsets::INSET_SHADOW
                            }
                        },
                ),

                batch_range: 0..0,
                extra_index: PhaseItemExtraIndex::None,
                indexed: true,
            });
        }
    }
}

pub fn prepare_shadows(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
    mut ui_meta: ResMut<BoxShadowMeta>,
    extracted_shadows: Res<ExtractedBoxShadows>,
    view_uniforms: Res<ViewUniforms>,
    box_shadow_pipeline: Res<BoxShadowPipeline>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    mut previous_len: Local<usize>,
) {
    ui_meta.vertices.clear();
    ui_meta.indices.clear();
    ui_meta.view_bind_group = None;
    for phase in phases.values_mut() {
        for item in phase.items.values_mut() {
            if extracted_shadows
                .box_shadows
                .get(&item.main_entity())
                .is_some_and(|(_, entries)| entries.contains_key(&item.entity()))
            {
                item.batch_range = 0..0;
            }
        }
    }
    if let Some(view_binding) = view_uniforms.uniforms.binding() {
        let mut batches: Vec<(Entity, UiShadowsBatch)> = Vec::with_capacity(*previous_len);

        ui_meta.view_bind_group = Some(render_device.create_bind_group(
            "box_shadow_view_bind_group",
            &pipeline_cache.get_bind_group_layout(&box_shadow_pipeline.view_layout),
            &BindGroupEntries::single(view_binding),
        ));

        // Buffer indexes
        let mut vertices_index = 0;
        let mut indices_index = 0;

        for ui_phase in phases.values_mut() {
            for item_index in 0..ui_phase.items.len() {
                let item = &mut ui_phase.items[item_index];
                let Some((extracted_camera_entity, box_shadow)) = extracted_shadows
                    .box_shadows
                    .get(&item.main_entity())
                    .and_then(|(extracted_camera_entity, sub_shadows)| {
                        sub_shadows
                            .get(&item.entity())
                            .map(|box_shadow| (extracted_camera_entity, box_shadow))
                    })
                else {
                    continue;
                };

                // Initialize the batch range to be zero-length initially.
                // We'll extend it as we accumulate items into this batch.
                item.batch_range = (item_index as u32)..(item_index as u32);
                if matches!(box_shadow.kind, BoxShadowKind::InvalidInset) {
                    continue;
                }
                let rect_size = box_shadow.bounds;

                // Specify the corners of the node
                let positions = QUAD_VERTEX_POSITIONS
                    .map(|pos| box_shadow.transform.transform_point2(pos * rect_size));

                if !matches!(box_shadow.kind, BoxShadowKind::Outer)
                    && positions.iter().any(|point| !point.is_finite())
                {
                    continue;
                }
                let uvs = [
                    Vec2::ZERO,
                    Vec2::new(box_shadow.bounds.x, 0.),
                    box_shadow.bounds,
                    Vec2::new(0., box_shadow.bounds.y),
                ]
                .map(|pos| pos / box_shadow.bounds);

                let vertices = clip_polygon(
                    box_shadow.clip.as_ref(),
                    &[
                        (positions[0], uvs[0]),
                        (positions[1], uvs[1]),
                        (positions[2], uvs[2]),
                        (positions[3], uvs[3]),
                    ],
                    Vec2::lerp,
                );
                if vertices.len() < 3 {
                    continue;
                }
                let inset = !matches!(box_shadow.kind, BoxShadowKind::Outer);
                let positive_area = |i: u32| {
                    if !inset {
                        return true;
                    }
                    let origin = vertices[0].0.as_dvec2();
                    let left = vertices[i as usize].0.as_dvec2() - origin;
                    let right = vertices[i as usize + 1].0.as_dvec2() - origin;
                    left.perp_dot(right).abs() > 0.0
                };
                let index_count = 3
                    * (1..vertices.len() as u32 - 1)
                        .filter(|&i| positive_area(i))
                        .count() as u32;
                if index_count == 0 {
                    continue;
                }
                let (mut flags, hole_center_size, hole_radius) = match box_shadow.kind {
                    BoxShadowKind::Outer => (0, [0.0; 4], [[0.0; 4]; 2]),
                    BoxShadowKind::Inset { hole: None } => (3, [0.0; 4], [[0.0; 4]; 2]),
                    BoxShadowKind::Inset { hole: Some(hole) } => (
                        1,
                        [hole.center.x, hole.center.y, hole.size.x, hole.size.y],
                        hole.radius.into(),
                    ),
                    BoxShadowKind::InvalidInset => unreachable!(),
                };

                if box_shadow.corner == ExtractedCorner::Continuous {
                    flags |= shader_flags::CONTINUOUS;
                    if !continuous_box_has_interior(box_shadow.size, box_shadow.radius) {
                        flags |= shader_flags::EMPTY_OUTER;
                    }
                    if let BoxShadowKind::Inset { hole: Some(hole) } = box_shadow.kind
                        && !continuous_box_has_interior(hole.size, hole.radius)
                    {
                        flags |= 2;
                    }
                }

                for vertex in &vertices {
                    ui_meta.vertices.push(BoxShadowVertex {
                        position: vertex.0.extend(0.).into(),
                        uvs: vertex.1.into(),
                        vertex_color: box_shadow.color.to_f32_array(),
                        size: box_shadow.size.into(),
                        radius: box_shadow.radius.into(),
                        blur: box_shadow.blur_radius,
                        bounds: rect_size.into(),
                        flags,
                        hole_center_size,
                        hole_radius,
                    });
                }

                for i in (1..vertices.len() as u32 - 1).filter(|&i| positive_area(i)) {
                    ui_meta.indices.push(indices_index);
                    ui_meta.indices.push(indices_index + i);
                    ui_meta.indices.push(indices_index + i + 1);
                }

                batches.push((
                    item.entity(),
                    UiShadowsBatch {
                        range: vertices_index..vertices_index + index_count,
                        camera: *extracted_camera_entity,
                    },
                ));

                vertices_index += index_count;
                indices_index += vertices.len() as u32;

                // shadows are sent to the gpu non-batched
                *ui_phase.items[item_index].batch_range_mut() =
                    item_index as u32..item_index as u32 + 1;
            }
        }
        ui_meta.vertices.write_buffer(&render_device, &render_queue);
        ui_meta.indices.write_buffer(&render_device, &render_queue);
        *previous_len = batches.len();
        commands.try_insert_batch(batches);
    }
}

pub type DrawBoxShadows = (SetItemPipeline, SetBoxShadowViewBindGroup<0>, DrawBoxShadow);

pub struct SetBoxShadowViewBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetBoxShadowViewBindGroup<I> {
    type Param = SRes<BoxShadowMeta>;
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

pub struct DrawBoxShadow;
impl<P: PhaseItem> RenderCommand<P> for DrawBoxShadow {
    type Param = SRes<BoxShadowMeta>;
    type ViewQuery = ();
    type ItemQuery = Read<UiShadowsBatch>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w UiShadowsBatch>,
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
