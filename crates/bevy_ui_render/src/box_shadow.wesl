import bevy_render::view::View;
import bevy_render::globals::Globals;
import package::ui::{
    select_corner_radius, sd_rounded_box, antialias
};
import package::corner_shape::{continuous_cut, continuous_box_distance};

const CONTINUOUS: u32 = 16384u;
const EMPTY_OUTER: u32 = 32768u;

const PI: f32 = 3.14159265358979323846;
const SAMPLES: u32 = constants::SHADOW_SAMPLES;

@group(0) @binding(0) var<uniform> view: View;

struct BoxShadowVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) point: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) size: vec2<f32>,
    @location(3) @interpolate(flat) radius_x: vec4<f32>,
    @location(4) @interpolate(flat) radius_y: vec4<f32>,
    @location(5) @interpolate(flat) blur: f32,
    @location(6) @interpolate(flat) flags: u32,
    @location(7) @interpolate(flat) hole_center_size: vec4<f32>,
    @location(8) @interpolate(flat) hole_radius_x: vec4<f32>,
    @location(9) @interpolate(flat) hole_radius_y: vec4<f32>,
}

fn gaussian(x: f32, sigma: f32) -> f32 {
    return exp(-(x * x) / (2. * sigma * sigma)) / (sqrt(2. * PI) * sigma);
}

/// Approximates the Gauss error function: https://en.wikipedia.org/wiki/Error_function
fn erf(p: vec2<f32>) -> vec2<f32> {
    let s = sign(p);
    let a = abs(p);
    // fourth degree polynomial approximation for erf
    var result = 1.0 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
    result = result * result;
    return s - s / (result * result);
}

fn horizontalRoundedBoxShadow(x: f32, y: f32, blur: f32, radius: vec2<f32>, half_size: vec2<f32>) -> f32 {
    var c = half_size.x;
    if 0.0 < min(radius.x, radius.y) {
        let d = min(half_size.y - radius.y - abs(y), 0.);
        c = half_size.x - radius.x + radius.x * sqrt(max(0., 1. - d * d / (radius.y * radius.y)));
    }
    let integral = 0.5 + 0.5 * erf((x + vec2(-c, c)) * (sqrt(0.5) / blur));
    return integral.y - integral.x;
}

fn roundedBoxShadow(
    lower: vec2<f32>,
    upper: vec2<f32>,
    point: vec2<f32>,
    blur: f32,
    corners_x: vec4<f32>,
    corners_y: vec4<f32>,
    flags: u32,
) -> f32 {
    if (flags & EMPTY_OUTER) != 0u { return 0.0; }
    let center = (lower + upper) * 0.5;
    let half_size = (upper - lower) * 0.5;
    let p = point - center;
    let low = p.y - half_size.y;
    let high = p.y + half_size.y;
    let start = clamp(-3. * blur, low, high);
    let end = clamp(3. * blur, low, high);
    let step = (end - start) / f32(SAMPLES);
    var y = start + step * 0.5;
    var value: f32 = 0.0;
    for (var i: u32 = 0; i < SAMPLES; i++) {
        if (flags & CONTINUOUS) != 0u {
            let row = p.y - y;
            let top = row + half_size.y;
            let bottom = half_size.y - row;
            let left = max(continuous_cut(top, vec2(corners_x.x, corners_y.x)),
                continuous_cut(bottom, vec2(corners_x.w, corners_y.w)));
            let right = max(continuous_cut(top, vec2(corners_x.y, corners_y.y)),
                continuous_cut(bottom, vec2(corners_x.z, corners_y.z)));
            let low_x = -half_size.x + left;
            let high_x = half_size.x - right;
            if high_x > low_x {
                let integral = erf((p.x - vec2(low_x, high_x)) * (sqrt(0.5) / blur));
                value += 0.5 * (integral.x - integral.y) * gaussian(y, blur) * step;
            }
        } else {
            let corner = select_corner_radius(p, corners_x, corners_y);
            value += horizontalRoundedBoxShadow(p.x, p.y - y, blur, corner, half_size) * gaussian(y, blur) * step;
        }
        y += step;
    }
    return value;
}

// The original erf polynomial, with saturation only where its correction
// is already smaller than half an f32 ULP. This avoids enormous squares.
fn inset_erf(value: f32) -> f32 {
    let a = abs(value);
    if a >= 8.0 { return sign(value); }
    var result = 1.0 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
    result = result * result;
    return sign(value) * (1.0 - 1.0 / (result * result));
}

fn inset_corner_cut(depth: f32, radius: vec2<f32>) -> f32 {
    if min(radius.x, radius.y) <= 0.0 || depth >= radius.y { return 0.0; }
    let u = clamp(depth / radius.y, 0.0, 1.0);
    return radius.x * (1.0 - sqrt(u * (2.0 - u)));
}

fn horizontal_inset_hole_integral(
    point: vec2<f32>,
    row_y: f32,
    half_size: vec2<f32>,
    radius_x: vec4<f32>,
    radius_y: vec4<f32>,
    flags: u32,
) -> f32 {
    if abs(row_y) >= half_size.y { return 0.0; }
    if (flags & CONTINUOUS) != 0u {
        let top = row_y + half_size.y;
        let bottom = half_size.y - row_y;
        let left = max(continuous_cut(top, vec2(radius_x.x, radius_y.x)),
            continuous_cut(bottom, vec2(radius_x.w, radius_y.w)));
        let right = max(continuous_cut(top, vec2(radius_x.y, radius_y.y)),
            continuous_cut(bottom, vec2(radius_x.z, radius_y.z)));
        let low = -half_size.x + left;
        let high = half_size.x - right;
        if high <= low { return 0.0; }
        return max(0.0, 0.5 * (inset_erf((point.x - low) * sqrt(0.5))
            - inset_erf((point.x - high) * sqrt(0.5))));
    }
    let left = select(vec2(radius_x.x, radius_y.x), vec2(radius_x.w, radius_y.w), row_y > 0.0);
    let right = select(vec2(radius_x.y, radius_y.y), vec2(radius_x.z, radius_y.z), row_y > 0.0);
    let depth = half_size.y - abs(row_y);
    let low = -half_size.x + inset_corner_cut(depth, left);
    let high = half_size.x - inset_corner_cut(depth, right);
    return max(0.0, 0.5 * (inset_erf((point.x - low) * sqrt(0.5))
        - inset_erf((point.x - high) * sqrt(0.5))));
}

fn inset_rounded_coverage(
    point: vec2<f32>, size: vec2<f32>, radius_x: vec4<f32>, radius_y: vec4<f32>,
    flags: u32,
) -> f32 {
    if (flags & CONTINUOUS) != 0u {
        return antialias(continuous_box_distance(point, size, radius_x, radius_y,
            (flags & EMPTY_OUTER) == 0u));
    }
    return antialias(sd_rounded_box(point, size, radius_x, radius_y));
}

fn inset_shadow_coverage(input: BoxShadowVertexOutput) -> f32 {
    let padding_coverage = inset_rounded_coverage(input.point, input.size, input.radius_x, input.radius_y, input.flags);
    if (input.flags & 2u) != 0u { return padding_coverage; }
    if input.blur == 0.0 {
        let hole_coverage = inset_rounded_coverage(
            input.point - input.hole_center_size.xy, input.hole_center_size.zw,
            input.hole_radius_x, input.hole_radius_y, input.flags & ~EMPTY_OUTER,
        );
        // The shared signed-distance difference, including coincident AA edges.
        return max(padding_coverage - min(padding_coverage, hole_coverage), 0.0);
    }
    let q = input.point / input.blur - input.hole_center_size.xy;
    let h = 0.5 * input.hole_center_size.zw;
    let start = max(-3.0, q.y - h.y);
    let end = min(3.0, q.y + h.y);
    if end <= start { return padding_coverage; }
    let step = (end - start) / f32(SAMPLES);
    var hole_coverage = 0.0;
    for (var i = 0u; i < SAMPLES; i++) {
        let z = start + (f32(i) + 0.5) * step;
        let horizontal = horizontal_inset_hole_integral(
            q, q.y - z, h, input.hole_radius_x, input.hole_radius_y, input.flags,
        );
        hole_coverage += horizontal * exp(-0.5 * z * z) / sqrt(2.0 * PI) * step;
    }
    return padding_coverage * (1.0 - clamp(hole_coverage, 0.0, 1.0));
}

@vertex
fn vertex(
    @location(0) vertex_position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) vertex_color: vec4<f32>,
    @location(3) size: vec2<f32>,
    @location(4) radius_x: vec4<f32>,
    @location(5) radius_y: vec4<f32>,
    @location(6) blur: f32,
    @location(7) bounds: vec2<f32>,
    @location(8) flags: u32,
    @location(9) hole_center_size: vec4<f32>,
    @location(10) hole_radius_x: vec4<f32>,
    @location(11) hole_radius_y: vec4<f32>,
) -> BoxShadowVertexOutput {
    var out: BoxShadowVertexOutput;
    out.position = view.clip_from_world * vec4(vertex_position, 1.0);
    out.point = (uv.xy - 0.5) * bounds;
    out.color = vertex_color;
    out.size = size;
    out.radius_x = radius_x;
    out.radius_y = radius_y;
    out.blur = blur;
    out.flags = flags;
    out.hole_center_size = hole_center_size;
    out.hole_radius_x = hole_radius_x;
    out.hole_radius_y = hole_radius_y;
    return out;
}

@fragment
fn fragment(
    in: BoxShadowVertexOutput,
) -> @location(0) vec4<f32> {
    if (in.flags & 1u) != 0u {
        return vec4(in.color.rgb, in.color.a * inset_shadow_coverage(in));
    }
    let g = in.color.a * roundedBoxShadow(-0.5 * in.size, 0.5 * in.size, in.point, max(in.blur, 0.01), in.radius_x, in.radius_y, in.flags);
    return vec4(in.color.rgb, g);
}
