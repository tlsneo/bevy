//! Continuous UI corners share one three-cubic contour and encoded reach convention.
//!
//! Radii remain layout values. These helpers convert them once to physical reaches,
//! derive actual inset contours, and classify empty contours during CPU preparation.
//! The shader uses the same reach encoding; it does not repeat strict classification.

use crate::ResolvedBorderRadius;
use bevy_math::{Rect, Vec2};
use bevy_reflect::prelude::*;
use bevy_sprite::BorderRect;
use core::cmp::Ordering;

/// The contour used to draw a node's corners.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Reflect)]
#[reflect(Default, PartialEq, Debug, Clone)]
#[cfg_attr(
    feature = "serialize",
    derive(serde::Serialize, serde::Deserialize),
    reflect(Serialize, Deserialize)
)]
pub enum CornerShape {
    /// The usual elliptical rounded corner.
    #[default]
    Round,
    /// A continuous corner formed by the shared three cubic segments.
    Continuous,
    /// An image-only leaf whose contour is resolved from its direct parent at extraction.
    ///
    /// This mode does not publish a new author shape or a layout radius.
    ParentContinuousImage,
}

/// Extent of the fixed source curve before normalization.
pub(crate) const CONTINUOUS_EXTENT: f32 = 1.5286648;
const FIRST_JOIN_X: f32 = 0.07491141;
const FIRST_JOIN_Y: f32 = 0.631494;

/// Encodes layout radii as physical reaches, with one directed narrowing.
///
/// Each root reach is fitted directly to the actual short half-side. Derived
/// reaches must instead use `inset_continuous_reaches`; fitting them here would
/// erase valid corners crossing the inner box's midpoint.
pub fn continuous_root_reaches(
    size: Vec2,
    radii: ResolvedBorderRadius,
) -> ResolvedBorderRadius {
    let limit = f64::from(size.min_element()).max(0.) * 0.5;
    let encode = |radius: Vec2| {
        normalize_corner(Vec2::new(
            floor_positive_f64((f64::from(CONTINUOUS_EXTENT) * f64::from(radius.x)).min(limit)),
            floor_positive_f64((f64::from(CONTINUOUS_EXTENT) * f64::from(radius.y)).min(limit)),
        ))
    };
    ResolvedBorderRadius {
        top_left: encode(radii.top_left),
        top_right: encode(radii.top_right),
        bottom_right: encode(radii.bottom_right),
        bottom_left: encode(radii.bottom_left),
    }
}

/// Returns the center and size encoded from the current actual rectangle.
///
/// Producers retain responsibility for finite, representable geometry and
/// genuine empty rectangles. The two operations each narrow only once.
pub fn continuous_box_metrics(rect: Rect) -> (Vec2, Vec2) {
    (
        Vec2::new(
            ((f64::from(rect.min.x) + f64::from(rect.max.x)) * 0.5) as f32,
            ((f64::from(rect.min.y) + f64::from(rect.max.y)) * 0.5) as f32,
        ),
        Vec2::new(
            (f64::from(rect.max.x) - f64::from(rect.min.x)) as f32,
            (f64::from(rect.max.y) - f64::from(rect.min.y)) as f32,
        ),
    )
}

/// Derives a contour from the same final inner center and size used for drawing.
pub fn inset_continuous_reaches(
    parent_size: Vec2,
    reaches: ResolvedBorderRadius,
    inner_center: Vec2,
    inner_size: Vec2,
) -> ResolvedBorderRadius {
    let inset = continuous_insets(parent_size, inner_center, inner_size);
    let shrink = |reach: Vec2, offset: Vec2| {
        if reach.x <= 0. || reach.y <= 0. {
            Vec2::ZERO
        } else {
            normalize_corner(Vec2::new(
                positive_sub_floor(reach.x, offset.x),
                positive_sub_floor(reach.y, offset.y),
            ))
        }
    };
    canonical_continuous_reaches(
        inner_size,
        ResolvedBorderRadius {
            top_left: shrink(reaches.top_left, inset.min_inset),
            top_right: shrink(
                reaches.top_right,
                Vec2::new(inset.max_inset.x, inset.min_inset.y),
            ),
            bottom_right: shrink(reaches.bottom_right, inset.max_inset),
            bottom_left: shrink(
                reaches.bottom_left,
                Vec2::new(inset.min_inset.x, inset.max_inset.y),
            ),
        },
    )
}

/// Restores opposing reach bounds after encoding the final actual geometry.
///
/// Only an existing opposing pair can be reduced. A single active corner is
/// retained even when its reach crosses the box or leaves no interior.
pub fn canonical_continuous_reaches(
    size: Vec2,
    reaches: ResolvedBorderRadius,
) -> ResolvedBorderRadius {
    let mut corners = [
        normalize_corner(reaches.top_left),
        normalize_corner(reaches.top_right),
        normalize_corner(reaches.bottom_right),
        normalize_corner(reaches.bottom_left),
    ];
    let left = corners[0].x.max(corners[3].x);
    let right = corners[1].x.max(corners[2].x);
    if left > 0. && right > 0. && positive_sum_order(left, right, size.x) > 0 {
        let bound = positive_sub_floor(size.x, left.min(right));
        let indices = if left >= right { [0, 3] } else { [1, 2] };
        for index in indices {
            corners[index].x = corners[index].x.min(bound);
            corners[index] = normalize_corner(corners[index]);
        }
    }
    let top = corners[0].y.max(corners[1].y);
    let bottom = corners[2].y.max(corners[3].y);
    if top > 0. && bottom > 0. && positive_sum_order(top, bottom, size.y) > 0 {
        let bound = positive_sub_floor(size.y, top.min(bottom));
        let indices = if top >= bottom { [0, 1] } else { [2, 3] };
        for index in indices {
            corners[index].y = corners[index].y.min(bound);
            corners[index] = normalize_corner(corners[index]);
        }
    }
    ResolvedBorderRadius {
        top_left: corners[0],
        top_right: corners[1],
        bottom_right: corners[2],
        bottom_left: corners[3],
    }
}

/// Classifies the final canonical contour once, before GPU preparation.
///
/// Canonical opposing reaches guarantee an interior with two or more active
/// corners. A sole corner requires a strict test of the opposite vertex;
/// contact alone has no interior. Inputs are finite qualified geometry.
pub fn continuous_box_has_interior(size: Vec2, reaches: ResolvedBorderRadius) -> bool {
    if size.x <= 0. || size.y <= 0. {
        return false;
    }
    let mut active = 0;
    let mut sole = Vec2::ZERO;
    for corner in [
        reaches.top_left,
        reaches.top_right,
        reaches.bottom_right,
        reaches.bottom_left,
    ] {
        if corner.x > 0. && corner.y > 0. {
            active += 1;
            sole = corner;
        }
    }
    active != 1 || continuous_corner_order(size, sole) == Ordering::Greater
}

/// Tests the closed cubic retained sides inside the original strict rectangle.
pub(crate) fn continuous_contains(
    size: Vec2,
    reaches: ResolvedBorderRadius,
    point: Vec2,
) -> bool {
    if !point.is_finite() || !size.is_finite() || size.x <= 0. || size.y <= 0. {
        return false;
    }
    let half = size * 0.5;
    if point.x.abs() >= half.x || point.y.abs() >= half.y {
        return false;
    }
    let local = [
        Vec2::new(half.x + point.x, half.y + point.y),
        Vec2::new(half.x - point.x, half.y + point.y),
        Vec2::new(half.x - point.x, half.y - point.y),
        Vec2::new(half.x + point.x, half.y - point.y),
    ];
    [
        reaches.top_left,
        reaches.top_right,
        reaches.bottom_right,
        reaches.bottom_left,
    ]
    .into_iter()
    .zip(local)
    .all(|(reach, q)| {
        reach.x <= 0. || reach.y <= 0.
            || continuous_corner_order(q, reach) != Ordering::Less
    })
}

fn normalize_corner(corner: Vec2) -> Vec2 {
    if corner.x <= 0. || corner.y <= 0. {
        Vec2::ZERO
    } else {
        corner
    }
}

fn floor_positive_f64(value: f64) -> f32 {
    let candidate = value as f32;
    if f64::from(candidate) > value {
        f32::from_bits(candidate.to_bits() - 1)
    } else {
        candidate
    }
}

fn positive_half_floor(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(if bits >> 23 > 1 {
        bits - (1 << 23)
    } else {
        bits >> 1
    })
}

fn positive_half_ceil(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(if bits >> 23 > 1 {
        bits - (1 << 23)
    } else {
        (bits >> 1) + (bits & 1)
    })
}

fn continuous_insets(
    parent_size: Vec2,
    inner_center: Vec2,
    inner_size: Vec2,
) -> BorderRect {
    let axis = |parent: f32, center: f32, inner: f32| {
        let outer_half = positive_half_floor(parent);
        // Actual empty inner rectangles keep their signed dimensions. Floor of
        // a negative half is minus the positive ceiling, including subnormals.
        let difference = if inner < 0. {
            positive_add_floor(outer_half, positive_half_ceil(-inner))
        } else {
            positive_sub_floor(outer_half, positive_half_floor(inner.abs()))
        };
        let near = positive_sub_floor(difference, center.abs());
        let far = positive_add_floor(difference, center.abs());
        if center >= 0. { (far, near) } else { (near, far) }
    };
    let (left, right) = axis(parent_size.x, inner_center.x, inner_size.x);
    let (top, bottom) = axis(parent_size.y, inner_center.y, inner_size.y);
    BorderRect {
        min_inset: Vec2::new(left, top),
        max_inset: Vec2::new(right, bottom),
    }
}

// This predicate depends only on IEEE bit fields, including subnormals.
// No floating addition, residual, contraction or flush-to-zero affects it.
fn positive_sum_order(a: f32, b: f32, c: f32) -> i32 {
    let large = a.to_bits().max(b.to_bits());
    let small = a.to_bits().min(b.to_bits());
    let bound = c.to_bits();
    if large >= bound {
        return if large == bound && small == 0 { 0 } else { 1 };
    }
    if small == 0 {
        return -1;
    }
    let large_exp = (large >> 23).max(1);
    let bound_exp = (bound >> 23).max(1);
    if bound_exp - large_exp > 1 {
        return -1;
    }
    let large_mantissa = (large & 0x7f_ffff) | if large >> 23 != 0 { 1 << 23 } else { 0 };
    let bound_mantissa = (bound & 0x7f_ffff) | if bound >> 23 != 0 { 1 << 23 } else { 0 };
    let aligned_bound = bound_mantissa << (bound_exp - large_exp);
    if (large_mantissa << 1) < aligned_bound {
        return -1;
    }
    // Sterbenz's interval now holds: c/2 <= large < c. Its exact difference
    // is representable and contains at most 24 significant bits.
    let difference = aligned_bound - large_mantissa;
    let leading = 31 - difference.leading_zeros();
    let shift = 23 - leading;
    let difference_bits = if large_exp > shift {
        ((large_exp - shift) << 23) | ((difference << shift) & 0x7f_ffff)
    } else {
        difference << (large_exp - 1)
    };
    match small.cmp(&difference_bits) {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

fn positive_sub_floor(a: f32, b: f32) -> f32 {
    if a.to_bits() <= b.to_bits() {
        return 0.;
    }
    if b.to_bits() == 0 {
        return a;
    }
    let mut candidate = (a - b).to_bits();
    if positive_sum_order(f32::from_bits(candidate), b, a) > 0 {
        candidate -= 1;
    }
    if positive_sum_order(f32::from_bits(candidate), b, a) == 0
        || (positive_sum_order(f32::from_bits(candidate), b, a) < 0
            && positive_sum_order(f32::from_bits(candidate + 1), b, a) > 0)
    {
        return f32::from_bits(candidate);
    }
    let mut low = 0;
    let mut high = a.to_bits();
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if positive_sum_order(f32::from_bits(middle), b, a) <= 0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    f32::from_bits(low)
}

fn positive_add_floor(a: f32, b: f32) -> f32 {
    if a.to_bits() == 0 {
        return b;
    }
    if b.to_bits() == 0 {
        return a;
    }
    let mut candidate = (a + b).to_bits();
    if positive_sum_order(a, b, f32::from_bits(candidate)) < 0 {
        candidate -= 1;
    }
    if positive_sum_order(a, b, f32::from_bits(candidate)) == 0
        || (positive_sum_order(a, b, f32::from_bits(candidate)) > 0
            && positive_sum_order(a, b, f32::from_bits(candidate + 1)) < 0)
    {
        return f32::from_bits(candidate);
    }
    let mut low = a.to_bits().max(b.to_bits());
    let mut high = f32::MAX.to_bits();
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if positive_sum_order(a, b, f32::from_bits(middle)) >= 0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    f32::from_bits(low)
}

fn positive_binary_parts(value: f32) -> (u32, i32) {
    let bits = value.to_bits();
    let exponent = bits >> 23;
    let fraction = bits & 0x7f_ffff;
    if exponent == 0 {
        let shift = fraction.leading_zeros() - 8;
        (fraction << shift, -149 - shift as i32)
    } else {
        (fraction | (1 << 23), exponent as i32 - 150)
    }
}

fn positive_product_order(a: f32, b: f32, c: f32, d: f32) -> Ordering {
    let (am, ae) = positive_binary_parts(a);
    let (bm, be) = positive_binary_parts(b);
    let (cm, ce) = positive_binary_parts(c);
    let (dm, de) = positive_binary_parts(d);
    let left = u64::from(am) * u64::from(bm);
    let right = u64::from(cm) * u64::from(dm);
    let left_leading = 63 - left.leading_zeros();
    let right_leading = 63 - right.leading_zeros();
    match (ae + be + left_leading as i32).cmp(&(ce + de + right_leading as i32)) {
        Ordering::Equal => (left << (47 - left_leading)).cmp(&(right << (47 - right_leading))),
        other => other,
    }
}

fn continuous_corner_order(size: Vec2, reach: Vec2) -> Ordering {
    if size.x >= reach.x || size.y >= reach.y {
        return Ordering::Greater;
    }
    if size.x <= 0. || size.y <= 0. {
        return Ordering::Less;
    }
    let (width_mantissa, width_exponent) = positive_binary_parts(size.x);
    let (height_mantissa, height_exponent) = positive_binary_parts(size.y);
    let (x_mantissa, x_exponent) = positive_binary_parts(reach.x);
    let (y_mantissa, y_exponent) = positive_binary_parts(reach.y);
    let dx = width_exponent - x_exponent;
    let dy = height_exponent - y_exponent;
    // For H < Ey the fixed first cubic has cut/Ex > 2^-77.
    // This is an exact outside proof, not a supported-size limit.
    if dx < -77 || (dx == -77 && width_mantissa <= x_mantissa)
        || dy < -77 || (dy == -77 && height_mantissa <= y_mantissa)
    {
        return Ordering::Less;
    }
    let upper = positive_product_order(size.y, CONTINUOUS_EXTENT, reach.y, FIRST_JOIN_Y);
    let mut middle = false;
    let mut swap = false;
    match upper {
        Ordering::Equal => {
            return positive_product_order(size.x, CONTINUOUS_EXTENT, reach.x, FIRST_JOIN_X);
        }
        Ordering::Greater => {
            if positive_product_order(size.x, CONTINUOUS_EXTENT, reach.x, FIRST_JOIN_X)
                != Ordering::Less
            {
                return Ordering::Greater;
            }
        }
        Ordering::Less => {
            match positive_product_order(size.y, CONTINUOUS_EXTENT, reach.y, FIRST_JOIN_X) {
                Ordering::Equal => {
                    return positive_product_order(size.x, CONTINUOUS_EXTENT, reach.x, FIRST_JOIN_Y);
                }
                Ordering::Greater => {
                    if positive_product_order(size.x, CONTINUOUS_EXTENT, reach.x, FIRST_JOIN_X)
                        != Ordering::Greater
                    {
                        return Ordering::Less;
                    }
                    if positive_product_order(size.x, CONTINUOUS_EXTENT, reach.x, FIRST_JOIN_Y)
                        != Ordering::Less
                    {
                        return Ordering::Greater;
                    }
                    middle = true;
                }
                Ordering::Less => {
                    if positive_product_order(size.x, CONTINUOUS_EXTENT, reach.x, FIRST_JOIN_Y)
                        != Ordering::Greater
                    {
                        return Ordering::Less;
                    }
                    swap = true;
                }
            }
        }
    }
    if swap {
        continuous_polynomial_order(
            [height_mantissa, width_mantissa, y_mantissa, x_mantissa],
            [dy, dx],
            false,
        )
    } else {
        continuous_polynomial_order(
            [width_mantissa, height_mantissa, x_mantissa, y_mantissa],
            [dx, dy],
            middle,
        )
    }
}

// Exact coefficients of F1(Ku,Kv) and -F2(Ku,Kv), multiplied by 2^147.
// The source points are their declared binary32 values, all integer / 2^27.
// These are fixed contour tables, not a general polynomial representation.
const FIRST_COEFFICIENTS: [(u32, u32, bool, [u64; 3]); 10] = [
    (0, 0, true, [0xdb746bb140fa387b, 0x519c89a37e1ac825, 0x0000000000000313]),
    (0, 1, false, [0x925d4313c2eea971, 0xf4d59cea7a505871, 0x0000000000000939]),
    (0, 2, true, [0x925d4313c2eea971, 0xf4d59cea7a505871, 0x0000000000000939]),
    (0, 3, false, [0xdb746bb140fa387b, 0x519c89a37e1ac825, 0x0000000000000313]),
    (1, 0, true, [0xeee5ec3111753bb4, 0xff39435e6b1e6503, 0x000000000000009c]),
    (1, 1, false, [0x7526de5c5b8c2400, 0x89125f8756b36e60, 0x0000000000000be3]),
    (1, 2, false, [0xd015e453f28eda88, 0xd7239ec876956890, 0x0000000000001d2d]),
    (2, 0, false, [0x2bbd9adcc68c9840, 0x7591209b304e1c87, 0x0000000000001ab0]),
    (2, 1, false, [0x6f28384290b44c40, 0xdae8b86b2c9a1acd, 0x0000000000005c47]),
    (3, 0, false, [0x25da46245b5cb600, 0xfde42cf120d72281, 0x0000000000006147]),
];

const MIDDLE_COEFFICIENTS: [(u32, u32, bool, [u64; 3]); 10] = [
    (0, 0, true, [0x1eb3db31fab40000, 0xbe701d573902b059, 0x00000000001d4f88]),
    (0, 1, false, [0xd503c35de5800000, 0xdbd1638f0ee1e8cb, 0x00000000005c7f8d]),
    (0, 2, true, [0x7b4998fe30000000, 0x1b309be2dd5c9c73, 0x00000000004f130c]),
    (0, 3, false, [0xd2189aba00000000, 0x007faf0210becc8d, 0x000000000005796e]),
    (1, 0, false, [0xd503c35de5800000, 0xdbd1638f0ee1e8cb, 0x00000000005c7f8d]),
    (1, 1, true, [0x4f45b08df0000000, 0x97794d04e34c9530, 0x00000000000e4b30]),
    (1, 2, false, [0x7649d02e00000000, 0x017f0d06323c65a9, 0x0000000000106c4a]),
    (2, 0, true, [0x7b4998fe30000000, 0x1b309be2dd5c9c73, 0x00000000004f130c]),
    (2, 1, false, [0x7649d02e00000000, 0x017f0d06323c65a9, 0x0000000000106c4a]),
    (3, 0, false, [0xd2189aba00000000, 0x007faf0210becc8d, 0x000000000005796e]),
];


fn continuous_polynomial_order(
    mantissas: [u32; 4],
    exponent_delta: [i32; 2],
    middle: bool,
) -> Ordering {
    let coefficients = if middle { &MIDDLE_COEFFICIENTS } else { &FIRST_COEFFICIENTS };
    let mut positive = [0; 9];
    let mut negative = [0; 9];
    for &(x_power, y_power, is_negative, coefficient) in coefficients {
        let factors = core::array::from_fn(|index| {
            if index < 3 {
                if (index as u32) < x_power { mantissas[0] } else { mantissas[2] }
            } else if (index as u32 - 3) < y_power {
                mantissas[1]
            } else {
                mantissas[3]
            }
        });
        let product = continuous_monomial_product(coefficient, factors);
        let shift = (231 + x_power as i32 * exponent_delta[0]
            + y_power as i32 * exponent_delta[1]) as u32;
        accumulate_continuous_monomial(
            if is_negative { &mut negative } else { &mut positive },
            product,
            shift,
        );
    }
    positive.iter().rev().cmp(negative.iter().rev())
}

fn continuous_monomial_product(coefficient: [u64; 3], factors: [u32; 6]) -> [u64; 5] {
    let mut product = [coefficient[0], coefficient[1], coefficient[2], 0, 0];
    for factor in factors {
        let mut carry = 0;
        for word in &mut product {
            let value = u128::from(*word) * u128::from(factor) + carry;
            *word = value as u64;
            carry = value >> 64;
        }
    }
    product
}

fn accumulate_continuous_monomial(sum: &mut [u64; 9], product: [u64; 5], shift: u32) {
    let word_offset = (shift / 64) as usize;
    let bit_offset = shift % 64;
    let mut carry = 0_u128;
    let mut previous = 0;
    for index in word_offset..sum.len() {
        let source = index - word_offset;
        let word = product.get(source).copied().unwrap_or(0);
        let shifted = if bit_offset == 0 {
            word
        } else {
            (word << bit_offset) | (previous >> (64 - bit_offset))
        };
        let value = u128::from(sum[index]) + u128::from(shifted) + carry;
        sum[index] = value as u64;
        carry = value >> 64;
        previous = word;
    }
}

#[cfg(test)]
mod tests;
