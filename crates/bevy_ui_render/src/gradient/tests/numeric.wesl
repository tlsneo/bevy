import bevy_ui_render::gradient::{normalized_radial_distance, conic_distance, linear_distance, interpolate_gradient};

struct Case {
    operation_flags: vec4<u32>,
    point_center: vec4<f32>,
    direction_range: vec4<f32>,
    start_color: vec4<f32>,
    end_color: vec4<f32>,
    hint_distance: vec4<f32>,
}
struct Result {
    distance: vec4<f32>,
    color: vec4<f32>,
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
        default: {}
    }
    results[index].distance = vec4(distance, 0.0, 0.0, 0.0);
    results[index].color = interpolate_gradient(
        distance, input.start_color, input.direction_range.z, input.end_color,
        input.direction_range.w, input.hint_distance.x, input.operation_flags.y,
    );
}
