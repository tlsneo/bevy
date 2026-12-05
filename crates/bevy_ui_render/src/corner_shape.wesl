// Shared continuous-corner encoding and three-cubic geometry.
// Radius payloads here are already physical reaches, never author radii.

const CONTINUOUS_EXTENT: f32 = 1.5286648;

// Exact ordering of finite nonnegative binary32 a+b and c. The floating
// operations in the directed-rounding helpers only propose a candidate.
fn positive_sum_order(a: f32, b: f32, c: f32) -> i32 {
    let large = max(bitcast<u32>(a), bitcast<u32>(b));
    let small = min(bitcast<u32>(a), bitcast<u32>(b));
    let bound = bitcast<u32>(c);
    if large >= bound {
        if large == bound && small == 0u { return 0; }
        return 1;
    }
    if small == 0u { return -1; }
    let large_exp = max(large >> 23u, 1u);
    let bound_exp = max(bound >> 23u, 1u);
    if bound_exp - large_exp > 1u { return -1; }
    let large_mantissa = (large & 0x7fffffu) | select(0u, 0x800000u, (large >> 23u) != 0u);
    let bound_mantissa = (bound & 0x7fffffu) | select(0u, 0x800000u, (bound >> 23u) != 0u);
    let aligned_bound = bound_mantissa << (bound_exp - large_exp);
    if (large_mantissa << 1u) < aligned_bound { return -1; }
    let difference = aligned_bound - large_mantissa;
    let leading = 31u - countLeadingZeros(difference);
    let shift = 23u - leading;
    var difference_bits: u32;
    if large_exp > shift {
        difference_bits = ((large_exp - shift) << 23u) | ((difference << shift) & 0x7fffffu);
    } else {
        difference_bits = difference << (large_exp - 1u);
    }
    if small < difference_bits { return -1; }
    if small > difference_bits { return 1; }
    return 0;
}

fn positive_sub_floor(a: f32, b: f32) -> f32 {
    if bitcast<u32>(a) <= bitcast<u32>(b) { return 0.0; }
    if bitcast<u32>(b) == 0u { return a; }
    var candidate = bitcast<u32>(a - b);
    if positive_sum_order(bitcast<f32>(candidate), b, a) > 0 {
        candidate -= 1u;
    }
    if positive_sum_order(bitcast<f32>(candidate), b, a) == 0 {
        return bitcast<f32>(candidate);
    }
    if positive_sum_order(bitcast<f32>(candidate), b, a) < 0
        && positive_sum_order(bitcast<f32>(candidate + 1u), b, a) > 0 {
        return bitcast<f32>(candidate);
    }
    var low = 0u;
    var high = bitcast<u32>(a);
    // The positive finite bit domain has fewer than 2^31 entries.
    while high - low > 1u {
        let middle = low + (high - low) / 2u;
        if positive_sum_order(bitcast<f32>(middle), b, a) <= 0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    return bitcast<f32>(low);
}

fn positive_add_floor(a: f32, b: f32) -> f32 {
    if bitcast<u32>(a) == 0u { return b; }
    if bitcast<u32>(b) == 0u { return a; }
    var candidate = bitcast<u32>(a + b);
    if positive_sum_order(a, b, bitcast<f32>(candidate)) < 0 {
        candidate -= 1u;
    }
    if positive_sum_order(a, b, bitcast<f32>(candidate)) == 0 {
        return bitcast<f32>(candidate);
    }
    if positive_sum_order(a, b, bitcast<f32>(candidate)) > 0
        && positive_sum_order(a, b, bitcast<f32>(candidate + 1u)) < 0 {
        return bitcast<f32>(candidate);
    }
    var low = max(bitcast<u32>(a), bitcast<u32>(b));
    var high = 0x7f7fffffu;
    while high - low > 1u {
        let middle = low + (high - low) / 2u;
        if positive_sum_order(a, b, bitcast<f32>(middle)) >= 0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    return bitcast<f32>(low);
}

fn positive_half_floor(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    if (bits >> 23u) > 1u { return bitcast<f32>(bits - 0x800000u); }
    return bitcast<f32>(bits >> 1u);
}

fn positive_half_ceil(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    if (bits >> 23u) > 1u { return bitcast<f32>(bits - 0x800000u); }
    return bitcast<f32>((bits >> 1u) + (bits & 1u));
}

fn continuous_axis_insets(parent: f32, center: f32, inner: f32) -> vec2<f32> {
    let outer_half = positive_half_floor(parent);
    let inner_bits = bitcast<u32>(inner);
    let magnitude = bitcast<f32>(inner_bits & 0x7fffffffu);
    var difference: f32;
    if (inner_bits & 0x80000000u) != 0u && (inner_bits & 0x7fffffffu) != 0u {
        // floor(-x/2) is -ceil(x/2), including negative odd subnormals.
        difference = positive_add_floor(outer_half, positive_half_ceil(magnitude));
    } else {
        difference = positive_sub_floor(outer_half, positive_half_floor(magnitude));
    }
    let center_bits = bitcast<u32>(center);
    let center_abs = bitcast<f32>(center_bits & 0x7fffffffu);
    let near = positive_sub_floor(difference, center_abs);
    let far = positive_add_floor(difference, center_abs);
    if (center_bits & 0x80000000u) == 0u { return vec2(far, near); }
    return vec2(near, far);
}

// The same final actual inner rectangle is used by CPU preparation and here.
// Returned order is left, top, right, bottom.
fn continuous_insets(
    parent_size: vec2<f32>, inner_center: vec2<f32>, inner_size: vec2<f32>
) -> vec4<f32> {
    let x = continuous_axis_insets(parent_size.x, inner_center.x, inner_size.x);
    let y = continuous_axis_insets(parent_size.y, inner_center.y, inner_size.y);
    return vec4(x.x, y.x, x.y, y.y);
}

fn canonical_continuous_reaches(
    size: vec2<f32>, reach_x: vec4<f32>, reach_y: vec4<f32>
) -> array<vec4<f32>, 2> {
    var x = bitcast<vec4<u32>>(reach_x);
    var y = bitcast<vec4<u32>>(reach_y);
    for (var index = 0u; index < 4u; index += 1u) {
        if x[index] == 0u || y[index] == 0u { x[index] = 0u; y[index] = 0u; }
    }
    let left = max(x.x, x.w);
    let right = max(x.y, x.z);
    if left != 0u && right != 0u
        && positive_sum_order(bitcast<f32>(left), bitcast<f32>(right), size.x) > 0 {
        let bound = bitcast<u32>(positive_sub_floor(size.x, bitcast<f32>(min(left, right))));
        if left >= right { x.x = min(x.x, bound); x.w = min(x.w, bound); }
        else { x.y = min(x.y, bound); x.z = min(x.z, bound); }
        for (var index = 0u; index < 4u; index += 1u) {
            if x[index] == 0u || y[index] == 0u { x[index] = 0u; y[index] = 0u; }
        }
    }
    let top = max(y.x, y.y);
    let bottom = max(y.z, y.w);
    if top != 0u && bottom != 0u
        && positive_sum_order(bitcast<f32>(top), bitcast<f32>(bottom), size.y) > 0 {
        let bound = bitcast<u32>(positive_sub_floor(size.y, bitcast<f32>(min(top, bottom))));
        if top >= bottom { y.x = min(y.x, bound); y.y = min(y.y, bound); }
        else { y.z = min(y.z, bound); y.w = min(y.w, bound); }
        for (var index = 0u; index < 4u; index += 1u) {
            if x[index] == 0u || y[index] == 0u { x[index] = 0u; y[index] = 0u; }
        }
    }
    return array<vec4<f32>, 2>(bitcast<vec4<f32>>(x), bitcast<vec4<f32>>(y));
}

fn inset_continuous_reaches(
    parent_size: vec2<f32>, reach_x: vec4<f32>, reach_y: vec4<f32>,
    inner_center: vec2<f32>, inner_size: vec2<f32>
) -> array<vec4<f32>, 2> {
    let insets = continuous_insets(parent_size, inner_center, inner_size);
    let dx = insets.xzzx;
    let dy = insets.yyww;
    var x = vec4(0.0);
    var y = vec4(0.0);
    for (var index = 0u; index < 4u; index += 1u) {
        if bitcast<u32>(reach_x[index]) != 0u && bitcast<u32>(reach_y[index]) != 0u {
            x[index] = positive_sub_floor(reach_x[index], dx[index]);
            y[index] = positive_sub_floor(reach_y[index], dy[index]);
        }
    }
    return canonical_continuous_reaches(inner_size, x, y);
}

// Source control points are the declared binary32 constants, normalized by K.
// Every consumer uses these same segments and endpoint values.
fn continuous_controls(segment: u32) -> array<vec2<f32>, 4> {
    if segment == 0u {
        return array<vec2<f32>, 4>(
            vec2(0.0, 1.0),
            vec2(0.0, 1.0884932 / CONTINUOUS_EXTENT),
            vec2(0.0, 0.868407 / CONTINUOUS_EXTENT),
            vec2(0.07491141, 0.631494) / CONTINUOUS_EXTENT
        );
    }
    if segment == 1u {
        return array<vec2<f32>, 4>(
            vec2(0.07491141, 0.631494) / CONTINUOUS_EXTENT,
            vec2(0.16906, 0.372824) / CONTINUOUS_EXTENT,
            vec2(0.372824, 0.16906) / CONTINUOUS_EXTENT,
            vec2(0.631494, 0.07491141) / CONTINUOUS_EXTENT
        );
    }
    return array<vec2<f32>, 4>(
        vec2(0.631494, 0.07491141) / CONTINUOUS_EXTENT,
        vec2(0.868407 / CONTINUOUS_EXTENT, 0.0),
        vec2(1.0884932 / CONTINUOUS_EXTENT, 0.0),
        vec2(1.0, 0.0)
    );
}

fn continuous_segment_point(segment: u32, parameter: f32, reach: vec2<f32>) -> vec2<f32> {
    let controls = continuous_controls(segment);
    if parameter == 0.0 { return controls[0] * reach; }
    if parameter == 1.0 { return controls[3] * reach; }
    let a = mix(controls[0], controls[1], parameter);
    let b = mix(controls[1], controls[2], parameter);
    let c = mix(controls[2], controls[3], parameter);
    return mix(mix(a, b, parameter), mix(b, c, parameter), parameter) * reach;
}

// A monotone inverse interval in one original segment. Its binary32 bit
// interval strictly shrinks until equality or adjacent parameter values;
// no epsilon borrowed from another subsystem or iteration budget is used.
// Equality is between evaluated f32 coordinates. It does not certify an exact
// original-curve inverse; evaluation and inverse errors remain separate.
fn continuous_parameter_interval(
    coordinate: f32, reach: vec2<f32>, axis: u32, segment: u32
) -> vec2<f32> {
    let start = continuous_segment_point(segment, 0.0, reach)[axis];
    let end = continuous_segment_point(segment, 1.0, reach)[axis];
    if axis == 0u {
        if coordinate <= start { return vec2(0.0); }
        if coordinate >= end { return vec2(1.0); }
    } else {
        if coordinate >= start { return vec2(0.0); }
        if coordinate <= end { return vec2(1.0); }
    }
    var low = 0u;
    var high = bitcast<u32>(1.0);
    while high - low > 1u {
        let middle = low + (high - low) / 2u;
        let parameter = bitcast<f32>(middle);
        let current = continuous_segment_point(segment, parameter, reach)[axis];
        if current == coordinate { return vec2(parameter); }
        if (axis == 0u && current < coordinate) || (axis != 0u && current > coordinate) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return vec2(bitcast<f32>(low), bitcast<f32>(high));
}

fn continuous_cut(depth: f32, reach: vec2<f32>) -> f32 {
    if bitcast<u32>(reach.x) == 0u || bitcast<u32>(reach.y) == 0u { return 0.0; }
    if depth <= 0.0 { return reach.x; }
    if depth >= reach.y { return 0.0; }
    var segment = 2u;
    if depth >= continuous_segment_point(0u, 1.0, reach).y {
        segment = 0u;
    } else if depth >= continuous_segment_point(1u, 1.0, reach).y {
        segment = 1u;
    }
    let interval = continuous_parameter_interval(depth, reach, 1u, segment);
    return continuous_segment_point(segment, interval.x + (interval.y - interval.x) * 0.5, reach).x;
}

// Only the existing half-pixel coverage band needs a nonsaturated distance.
// Check the component bound before any potentially large square or product.
fn continuous_clamped_length(displacement: vec2<f32>) -> f32 {
    if max(abs(displacement.x), abs(displacement.y)) >= 0.5 { return 0.5; }
    return min(0.5, sqrt(dot(displacement, displacement)));
}

fn continuous_line_distance(
    point: vec2<f32>, start: vec2<f32>, end: vec2<f32>
) -> f32 {
    // An exterior point cannot be in this segment's half-pixel AA band.
    // This also bounds any opposing-sign physical residual by |segment|+.5.
    if any(point < min(start, end) - vec2(0.5))
        || any(point > max(start, end) + vec2(0.5)) {
        return 0.5;
    }
    let displacement = point - start;
    let segment = end - start;
    let scale = max(1.0, max(
        max(abs(displacement.x), abs(displacement.y)),
        max(abs(segment.x), abs(segment.y))
    ));
    let scaled_point = displacement / scale;
    let scaled_segment = segment / scale;
    let numerator = dot(scaled_point, scaled_segment);
    let denominator = dot(scaled_segment, scaled_segment);
    // Endpoint tests precede division. A collapsed segment, including a
    // denominator rounded to zero, cannot cause a 0/0 projection.
    if numerator <= 0.0 { return continuous_clamped_length(displacement); }
    if numerator >= denominator { return continuous_clamped_length(point - end); }
    let parameter = numerator / denominator;
    // Retain physical coordinates for the final residual; this avoids losing
    // a small physical axis by multiplying a normalized residual by a huge scale.
    return continuous_clamped_length(displacement - parameter * segment);
}

// Exact upward power-of-two exponent for a positive finite binary32 value.
// No logarithm, floating residual or subnormal arithmetic determines the bound.
fn continuous_ceil_exponent(input: f32) -> i32 {
    let bits = bitcast<u32>(input);
    let exponent = bits >> 23u;
    let fraction = bits & 0x7fffffu;
    if exponent != 0u {
        return i32(exponent) - 127 + select(0, 1, fraction != 0u);
    }
    let top = 31u - countLeadingZeros(fraction);
    return i32(top) - 149 + select(0, 1, fraction != (1u << top));
}

// A conservative bound M_[a,b] <= 2^m for the original segment parameter.
// The fixed control points prove the component bounds used here:
// first (Ex*b/2, Ey), middle (Ex/2, Ey/2), last (Ex, Ey*(1-a)/2).
// Their L1 bound covers the Euclidean second derivative, without forming M.
fn continuous_local_second_exponent(
    segment: u32, reach: vec2<f32>, lower: f32, upper: f32
) -> i32 {
    let x = continuous_ceil_exponent(reach.x);
    let y = continuous_ceil_exponent(reach.y);
    if segment == 0u {
        return max(x + continuous_ceil_exponent(upper) - 1, y) + 1;
    }
    if segment == 1u { return max(x, y); }
    var remaining = 1.0;
    if lower > 0.5 {
        remaining = positive_sub_floor(1.0, lower);
    }
    return max(x, y + continuous_ceil_exponent(remaining) - 1) + 1;
}

fn continuous_local_step(
    segment: u32, reach: vec2<f32>, lower: f32, upper: f32
) -> f32 {
    let exponent = continuous_local_second_exponent(segment, reach, lower, upper);
    let k = max(0, (exponent + 6) / 2);
    // 0 <= k <= 67. The step is an exact normal power of two.
    return bitcast<f32>(u32(127 - k) << 23u);
}

fn continuous_segment_distance(
    point: vec2<f32>, reach: vec2<f32>, segment: u32
) -> f32 {
    let vertical = continuous_parameter_interval(point.x, reach, 0u, segment);
    let horizontal = continuous_parameter_interval(point.y, reach, 1u, segment);
    // Clamp to the monotone nearest-point interval, then to the AA square.
    let lower = max(min(vertical.x, horizontal.x), max(
        continuous_parameter_interval(point.x - 0.5, reach, 0u, segment).x,
        continuous_parameter_interval(point.y + 0.5, reach, 1u, segment).x
    ));
    let upper = min(max(vertical.y, horizontal.y), min(
        continuous_parameter_interval(point.x + 0.5, reach, 0u, segment).y,
        continuous_parameter_interval(point.y - 0.5, reach, 1u, segment).y
    ));
    if lower > upper { return 0.5; }
    var previous = continuous_segment_point(segment, lower, reach);
    var distance = continuous_clamped_length(point - previous);
    if lower == upper { return distance; }
    let step = continuous_local_step(segment, reach, lower, upper);
    let final_bits = bitcast<u32>(upper);
    var current_bits = bitcast<u32>(lower);
    while current_bits < final_bits {
        let current = bitcast<f32>(current_bits);
        let proposed = bitcast<u32>(positive_add_floor(current, step));
        // Ordinary steps have M*dt^2/8 <= 1/256. Only when the directed sum
        // cannot advance do we take the adjacent representable parameter.
        // Its separate geometric quantization bound is Q=2^m*dt^2/8;
        // it is not a claim of 1/255 total accuracy at extreme coordinates.
        let next_bits = min(final_bits, max(proposed, current_bits + 1u));
        let next = continuous_segment_point(segment, bitcast<f32>(next_bits), reach);
        distance = min(distance, continuous_line_distance(point, previous, next));
        previous = next;
        current_bits = next_bits;
    }
    return distance;
}

fn continuous_corner_distance(point: vec2<f32>, reach: vec2<f32>) -> f32 {
    if bitcast<u32>(reach.x) == 0u || bitcast<u32>(reach.y) == 0u { return -0.5; }
    // Past an endpoint the original rectangle already supplies the straight edge.
    if point.x >= reach.x || point.y >= reach.y { return -0.5; }
    if point.x <= -0.5 || point.y <= -0.5 { return 0.5; }
    let retained = point.x >= continuous_cut(point.y, reach);
    var distance = 0.5;
    for (var segment = 0u; segment < 3u; segment += 1u) {
        distance = min(distance, continuous_segment_distance(point, reach, segment));
    }
    return select(distance, -distance, retained);
}

// The CPU classifies the final actual contour once. All four corner
// constraints participate: an inset corner can cross the box's midpoint.
fn continuous_box_distance(
    point: vec2<f32>, size: vec2<f32>,
    reach_x: vec4<f32>, reach_y: vec4<f32>, has_interior: bool
) -> f32 {
    if !has_interior { return 0.5; }
    let half = size * 0.5;
    let straight = max(abs(point.x) - half.x, abs(point.y) - half.y);
    if straight >= 0.5 { return 0.5; }
    var distance = max(-0.5, straight);
    let points = array<vec2<f32>, 4>(
        vec2(half.x + point.x, half.y + point.y),
        vec2(half.x - point.x, half.y + point.y),
        vec2(half.x - point.x, half.y - point.y),
        vec2(half.x + point.x, half.y - point.y)
    );
    for (var corner = 0u; corner < 4u; corner += 1u) {
        distance = max(distance, continuous_corner_distance(
            points[corner], vec2(reach_x[corner], reach_y[corner])
        ));
    }
    return min(0.5, distance);
}
