import bevy_ui_render::gradient::{normalized_radial_distance, conic_distance, linear_distance, interpolate_gradient};
import bevy_ui_render::corner_shape::{
    positive_sum_order, positive_sub_floor, positive_add_floor,
    canonical_continuous_reaches, continuous_insets, inset_continuous_reaches, continuous_box_distance
};
import bevy_ui_render::ui::{draw_uinode_background, draw_uinode_border};

struct Case {
    operation_flags: vec4<u32>,
    point_center: vec4<f32>,
    direction_range: vec4<f32>,
    start_color: vec4<f32>,
    end_color: vec4<f32>,
    hint_distance: vec4<f32>,
}
struct Result {
    distance: vec4<u32>,
    color: vec4<u32>,
}
@group(0) @binding(0) var<storage, read> cases: array<Case>;
@group(0) @binding(1) var<storage, read_write> results: array<Result>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let index = invocation.x;
    let input = cases[index];
    var distance = input.hint_distance.y;
    switch input.operation_flags.x {
        case 0u: {
            distance = normalized_radial_distance(input.point_center.xy, input.point_center.zw, input.direction_range.xy);
        }
        case 1u: {
            distance = conic_distance(input.direction_range.xy, input.point_center.xy, input.point_center.zw);
        }
        case 2u: {
            distance = linear_distance(input.point_center.xy, input.point_center.zw, input.direction_range.xy);
        }
        case 4u: {
            results[index].distance = vec4(
                bitcast<u32>(positive_sum_order(input.point_center.x, input.point_center.y, input.point_center.z)),
                bitcast<u32>(positive_sub_floor(input.point_center.x, input.point_center.y)),
                bitcast<u32>(positive_add_floor(input.point_center.x, input.point_center.y)), 0u);
            results[index].color = vec4(0u);
            return;
        }
        case 5u: {
            let reaches = canonical_continuous_reaches(input.point_center.xy, input.start_color, input.end_color);
            results[index].distance = bitcast<vec4<u32>>(reaches[0]);
            results[index].color = bitcast<vec4<u32>>(reaches[1]);
            return;
        }
        case 6u: {
            results[index].distance = bitcast<vec4<u32>>(continuous_insets(input.point_center.xy, input.point_center.zw, input.direction_range.xy));
            results[index].color = vec4(0u);
            return;
        }
        case 7u: {
            let reaches = inset_continuous_reaches(input.point_center.xy, input.start_color, input.end_color, input.point_center.zw, input.direction_range.xy);
            results[index].distance = bitcast<vec4<u32>>(reaches[0]);
            results[index].color = bitcast<vec4<u32>>(reaches[1]);
            return;
        }
        case 8u: {
            var color: vec4<f32>;
            if input.operation_flags.z == 0u {
                color = draw_uinode_background(vec4(1.0), input.point_center.xy, input.point_center.zw,
                    input.start_color, input.end_color, input.direction_range, input.operation_flags.y);
            } else {
                color = draw_uinode_border(vec4(1.0), input.point_center.xy, input.point_center.zw,
                    input.start_color, input.end_color, input.direction_range, input.operation_flags.y);
            }
            results[index].distance = vec4(0u);
            results[index].color = bitcast<vec4<u32>>(color);
            return;
        }
        case 9u: {
            let value = continuous_box_distance(input.point_center.xy, input.point_center.zw,
                input.start_color, input.end_color, input.operation_flags.y != 0u);
            results[index].distance = bitcast<vec4<u32>>(vec4(value, 0.0, 0.0, 0.0));
            results[index].color = vec4(0u);
            return;
        }
        default: {}
    }
    results[index].distance = bitcast<vec4<u32>>(vec4(distance, 0.0, 0.0, 0.0));
    results[index].color = bitcast<vec4<u32>>(interpolate_gradient(
        distance, input.start_color, input.direction_range.z, input.end_color,
        input.direction_range.w, input.hint_distance.x, input.operation_flags.y,
    ));
}
