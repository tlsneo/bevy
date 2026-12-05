use super::*;

fn arrays(radius: ResolvedBorderRadius) -> [[f32; 4]; 2] {
    [
        [
            radius.top_left.x,
            radius.top_right.x,
            radius.bottom_right.x,
            radius.bottom_left.x,
        ],
        [
            radius.top_left.y,
            radius.top_right.y,
            radius.bottom_right.y,
            radius.bottom_left.y,
        ],
    ]
}

fn radius(values: [[f32; 4]; 2]) -> ResolvedBorderRadius {
    ResolvedBorderRadius {
        top_left: Vec2::new(values[0][0], values[1][0]),
        top_right: Vec2::new(values[0][1], values[1][1]),
        bottom_right: Vec2::new(values[0][2], values[1][2]),
        bottom_left: Vec2::new(values[0][3], values[1][3]),
    }
}

pub(super) fn assert_continuous_numeric(
    device: &RenderDevice,
    queue: &RenderQueue,
    cache: &mut PipelineCache,
    shader: Handle<Shader>,
) {
    let mut bit_cases = Vec::<(String, NumericInput, [[u32; 4]; 2])>::new();
    let f = f32::from_bits;
    for (label, a, b, c, order, difference, sum) in [
        ("zero", 0.0, 0.0, 0.0, 0_i32, 0_u32, 0_u32),
        ("subnormal-sum", f(1), f(2), f(3), 0, 0, 3),
        (
            "tiny-after-one",
            1.0,
            f(1),
            1.0,
            1,
            0x3f7f_ffff,
            0x3f80_0000,
        ),
        (
            "minimum-normal-step",
            f(0x0080_0000),
            f(1),
            f(0x0080_0001),
            0,
            0x007f_ffff,
            0x0080_0001,
        ),
        (
            "largest-subnormal",
            f(0x007f_ffff),
            f(1),
            f(0x0080_0000),
            0,
            0x007f_fffe,
            0x0080_0000,
        ),
        (
            "tie-at-one",
            1.0,
            f(0x3380_0000),
            1.0,
            1,
            0x3f7f_ffff,
            0x3f80_0000,
        ),
        (
            "next-at-one",
            1.0,
            f(0x3400_0000),
            f(0x3f80_0001),
            0,
            0x3f7f_fffe,
            0x3f80_0001,
        ),
        (
            "tie-at-one-half",
            1.5,
            f(0x3380_0000),
            1.5,
            1,
            0x3fbf_ffff,
            0x3fc0_0000,
        ),
        (
            "strict-below-neighbor",
            1.5,
            f(0x3380_0000),
            f(0x3fc0_0001),
            -1,
            0x3fbf_ffff,
            0x3fc0_0000,
        ),
    ] {
        let mut input = NumericInput::constant_color();
        input.operation_flags[0] = 4;
        input.point_center = [a, b, c, 0.0];
        bit_cases.push((
            format!("continuous-floor-{label}"),
            input,
            [[order as u32, difference, sum, 0], [0; 4]],
        ));
    }

    for (label, size, before, expected) in [
        (
            "larger-pair",
            [1.0, 1.0],
            [[f(0x3f00_0001), 0.5, 0.0, 0.0], [0.4, 0.4, 0.0, 0.0]],
            [[0.5, 0.5, 0.0, 0.0], [0.4, 0.4, 0.0, 0.0]],
        ),
        (
            "equal-pair-left",
            [1.0, 1.0],
            [
                [f(0x3f00_0001), f(0x3f00_0001), 0.0, 0.0],
                [0.4, 0.4, 0.0, 0.0],
            ],
            [
                [f(0x3eff_fffe), f(0x3f00_0001), 0.0, 0.0],
                [0.4, 0.4, 0.0, 0.0],
            ],
        ),
        (
            "single-cross-midline",
            [8.0, 8.0],
            [[50.0, 0.0, 0.0, 0.0], [50.0, 0.0, 0.0, 0.0]],
            [[50.0, 0.0, 0.0, 0.0], [50.0, 0.0, 0.0, 0.0]],
        ),
        (
            "zero-angle",
            [1.0, 1.0],
            [[0.5, 0.0, 0.0, 0.0], [0.0; 4]],
            [[0.0; 4]; 2],
        ),
        (
            "subnormal-pair",
            [f(5), 2.0],
            [[f(3), f(3), 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
            [[f(2), f(3), 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        ),
    ] {
        let cpu = arrays(canonical_continuous_reaches(
            Vec2::from_array(size),
            radius(before),
        ));
        assert_eq!(
            cpu.map(|v| v.map(f32::to_bits)),
            expected.map(|v| v.map(f32::to_bits)),
            "{label}: CPU oracle"
        );
        let mut input = NumericInput::constant_color();
        input.operation_flags[0] = 5;
        input.point_center = [size[0], size[1], 0.0, 0.0];
        input.start_color = before[0];
        input.end_color = before[1];
        bit_cases.push((
            format!("continuous-canonical-{label}"),
            input,
            expected.map(|v| v.map(f32::to_bits)),
        ));
    }

    for (label, parent, center, inner, expected) in [
        (
            "asymmetric",
            [100.0, 80.0],
            [5.0, -3.0],
            [70.0, 50.0],
            [20.0, 12.0, 10.0, 18.0],
        ),
        (
            "old-inner-one",
            [1.0, 2.0],
            [0.0; 2],
            [f(0x3380_0000), 2.0],
            [f(0x3eff_ffff), 0.0, f(0x3eff_ffff), 0.0],
        ),
        (
            "signed-empty",
            [8.0, 10.0],
            [1.0, -2.0],
            [-4.0, -6.0],
            [7.0, 6.0, 5.0, 10.0],
        ),
        (
            "signed-subnormal",
            [0.0; 2],
            [0.0; 2],
            [-f(1), -f(3)],
            [f(1), f(2), f(1), f(2)],
        ),
        (
            "signed-normal-boundary",
            [0.0; 2],
            [0.0; 2],
            [-f(0x0080_0001); 2],
            [f(0x0040_0001); 4],
        ),
    ] {
        let mut input = NumericInput::constant_color();
        input.operation_flags[0] = 6;
        input.point_center = [parent[0], parent[1], center[0], center[1]];
        input.direction_range = [inner[0], inner[1], 0.0, 0.0];
        bit_cases.push((
            format!("continuous-insets-{label}"),
            input,
            [expected.map(f32::to_bits), [0; 4]],
        ));
    }

    for (label, parent, center, inner, before, expected) in [
        (
            "signed-zero-inner",
            [8.0; 2],
            [0.0; 2],
            [-0.0, 8.0],
            [[4.0, 0.0, 0.0, 0.0]; 2],
            [[0.0; 4]; 2],
        ),
        (
            "asymmetric",
            [100.0, 80.0],
            [5.0, -3.0],
            [70.0, 50.0],
            [[40.0; 4]; 2],
            [[20.0, 30.0, 30.0, 20.0], [28.0, 28.0, 22.0, 22.0]],
        ),
        (
            "old-inner-one",
            [1.0, 2.0],
            [0.0; 2],
            [f(0x3380_0000), 2.0],
            [[0.5, 0.5, 0.0, 0.0]; 2],
            [
                [f(0x3300_0000), f(0x3300_0000), 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
            ],
        ),
        (
            "single-cross-midline",
            [100.0; 2],
            [-45.0; 2],
            [10.0; 2],
            [[50.0, 0.0, 0.0, 0.0]; 2],
            [[50.0, 0.0, 0.0, 0.0]; 2],
        ),
    ] {
        let cpu = arrays(inset_continuous_reaches(
            Vec2::from_array(parent),
            radius(before),
            Vec2::from_array(center),
            Vec2::from_array(inner),
        ));
        assert_eq!(
            cpu.map(|v| v.map(f32::to_bits)),
            expected.map(|v| v.map(f32::to_bits)),
            "{label}: CPU oracle"
        );
        let mut input = NumericInput::constant_color();
        input.operation_flags[0] = 7;
        input.point_center = [parent[0], parent[1], center[0], center[1]];
        input.direction_range = [inner[0], inner[1], 0.0, 0.0];
        input.start_color = before[0];
        input.end_color = before[1];
        bit_cases.push((
            format!("continuous-derived-{label}"),
            input,
            expected.map(|v| v.map(f32::to_bits)),
        ));
    }

    let mut coverage_cases = Vec::<(String, NumericInput, f32, f32)>::new();
    let mut add_coverage = |label: &str,
                            size: Vec2,
                            reach: ResolvedBorderRadius,
                            border: BorderRect,
                            point: Vec2,
                            draw_border: bool,
                            alpha: f32,
                            tolerance: f32| {
        // This is the actual original Prepare producer, not a parallel flag model.
        let (flags, payload) = continuous_node_payload(size, reach, border);
        let mut input = NumericInput::constant_color();
        input.operation_flags = [
            8,
            flags
                | if draw_border {
                    shader_flags::BORDER_ALL
                } else {
                    0
                },
            u32::from(draw_border),
            0,
        ];
        input.point_center = [point.x, point.y, size.x, size.y];
        input.direction_range = payload;
        [input.start_color, input.end_color] = arrays(reach);
        coverage_cases.push((label.into(), input, alpha, tolerance));
    };
    let sole = |e: f32| ResolvedBorderRadius {
        top_left: Vec2::splat(e),
        ..ResolvedBorderRadius::ZERO
    };
    let counterexample = 2.0976338386535645_f32;
    add_coverage(
        "empty-outer-and-inner",
        Vec2::splat(8.0),
        sole(50.0),
        BorderRect::ZERO,
        Vec2::ZERO,
        false,
        0.0,
        0.0,
    );
    add_coverage(
        "empty-outer-border",
        Vec2::splat(8.0),
        sole(50.0),
        BorderRect {
            min_inset: Vec2::splat(1.0),
            max_inset: Vec2::splat(1.0),
        },
        Vec2::ZERO,
        true,
        0.0,
        0.0,
    );
    add_coverage(
        "strict-lower-empty",
        Vec2::splat(f(counterexample.to_bits() - 1)),
        sole(11.0),
        BorderRect::ZERO,
        Vec2::splat(0.5 * f(counterexample.to_bits() - 1)),
        false,
        0.0,
        0.0,
    );
    add_coverage(
        "strict-real-counterexample",
        Vec2::splat(counterexample),
        sole(11.0),
        BorderRect::ZERO,
        Vec2::splat(0.5 * counterexample),
        false,
        0.5,
        1.0 / 255.0,
    );
    add_coverage(
        "connection-contact-empty",
        Vec2::new(0.07491141, 0.631494),
        sole(1.5286648273468018),
        BorderRect::ZERO,
        Vec2::ZERO,
        false,
        0.0,
        0.0,
    );
    let thin_inner = BorderRect {
        min_inset: Vec2::ZERO,
        max_inset: Vec2::splat(92.0),
    };
    add_coverage(
        "empty-inner-background",
        Vec2::splat(100.0),
        sole(50.0),
        thin_inner,
        Vec2::splat(-46.0),
        false,
        0.0,
        0.0,
    );
    add_coverage(
        "empty-inner-border",
        Vec2::splat(100.0),
        sole(50.0),
        thin_inner,
        Vec2::ZERO,
        true,
        1.0,
        0.0,
    );
    add_coverage(
        "ordinary-continuous-interior",
        Vec2::splat(100.0),
        sole(50.0),
        BorderRect::ZERO,
        Vec2::ZERO,
        false,
        1.0,
        0.0,
    );

    let aa_cases = continuous_aa_cases();
    let inputs: Vec<_> = bit_cases
        .iter()
        .map(|(_, input, _)| *input)
        .chain(coverage_cases.iter().map(|(_, input, _, _)| *input))
        .chain(aa_cases.iter().map(|case| case.input))
        .collect();
    let results = read_numeric_results(device, queue, cache, shader, &inputs);
    for ((label, _, expected), actual) in bit_cases.iter().zip(&results) {
        let actual = [
            actual.distance.map(f32::to_bits),
            actual.color.map(f32::to_bits),
        ];
        println!("{label}: gpu_bits={actual:?} expected_bits={expected:?}");
        assert_eq!(&actual, expected, "{label}: CPU/oracle/WESL diverged");
    }
    for ((label, input, alpha, tolerance), actual) in
        coverage_cases.iter().zip(&results[bit_cases.len()..])
    {
        println!(
            "continuous-payload-{label}: flags={} inner={:?} gpu_alpha={} expected={alpha}",
            input.operation_flags[1], input.direction_range, actual.color[3]
        );
        assert!(
            actual.color[3].is_finite() && (actual.color[3] - alpha).abs() <= *tolerance,
            "{label}: actual original UI shader"
        );
    }
    println!(
        "continuous native encoded_cases={} actual_ui_payload_cases={}",
        bit_cases.len(),
        coverage_cases.len()
    );
    let mut max_error = 0.0_f64;
    for (case, actual) in aa_cases
        .iter()
        .zip(&results[bit_cases.len() + coverage_cases.len()..])
    {
        let distance = actual.distance[0];
        assert!(
            distance.is_finite() && (-0.5..=0.5).contains(&distance),
            "{}: finite bounded GPU distance {distance}",
            case.label
        );
        if let Some(expected) = case.expected_alpha {
            let actual = (0.5 - f64::from(distance)).clamp(0.0, 1.0);
            let error = (actual - expected).abs();
            max_error = max_error.max(error);
            assert!(
                error <= case.tolerance,
                "{}: actual={actual:.9} independent_cubic={expected:.9} error={error:.9}",
                case.label
            );
        } else {
            println!(
                "continuous finite-termination {}: distance={distance}",
                case.label
            );
        }
    }
    println!("continuous actual GPU cubic/termination cases={} maximum normal-domain alpha error={max_error:.9}", aa_cases.len());
}

struct AaCase {
    label: String,
    input: NumericInput,
    expected_alpha: Option<f64>,
    tolerance: f64,
}

fn continuous_aa_cases() -> Vec<AaCase> {
    use crate::continuous_corner_tests::{oracle_coverage, oracle_curve};
    let mut cases = Vec::new();
    let mut add = |label: String,
                   point: Vec2,
                   size: Vec2,
                   reach: Vec2,
                   has_interior: bool,
                   expected_alpha: Option<f64>,
                   tolerance: f64| {
        let mut input = NumericInput::constant_color();
        input.operation_flags = [9, u32::from(has_interior), 0, 0];
        input.point_center = [point.x, point.y, size.x, size.y];
        input.start_color = [reach.x, 0.0, 0.0, 0.0];
        input.end_color = [reach.y, 0.0, 0.0, 0.0];
        cases.push(AaCase {
            label,
            input,
            expected_alpha,
            tolerance,
        });
    };
    for reach in [
        [2.0_f64, 2.0],
        [40.0, 2.0],
        [2.0, 40.0],
        [40.0, 40.0],
        [0.25, 2.0],
        [2.0, 0.25],
    ] {
        let size = Vec2::new(2.0 * reach[0] as f32, 2.0 * reach[1] as f32);
        for segment in 0..3 {
            for index in 0..=16 {
                let t = f64::from(index) / 16.0;
                let q = oracle_curve(segment, t, reach);
                let a = oracle_curve(segment, (t - 0.000001).max(0.0), reach);
                let b = oracle_curve(segment, (t + 0.000001).min(1.0), reach);
                let tangent = [b[0] - a[0], b[1] - a[1]];
                let length = tangent[0].hypot(tangent[1]);
                for offset in [-0.49, -0.25, 0.0, 0.25, 0.49] {
                    let point = Vec2::new(
                        (q[0] + offset * tangent[1] / length - reach[0]) as f32,
                        (q[1] - offset * tangent[0] / length - reach[1]) as f32,
                    );
                    let expected = oracle_coverage(
                        [f64::from(point.x), f64::from(point.y)],
                        [f64::from(size.x), f64::from(size.y)],
                        [reach, [0.0; 2], [0.0; 2], [0.0; 2]],
                        true,
                    );
                    add(
                        format!("normal-AA-E{reach:?}-s{segment}-t{index}/16-o{offset}"),
                        point,
                        size,
                        Vec2::new(reach[0] as f32, reach[1] as f32),
                        true,
                        Some(expected),
                        1.0 / 255.0 + 1.0 / 65536.0,
                    );
                }
            }
        }
    }
    let huge = f32::from_bits(0x7680_0000);
    let q = Vec2::new(f32::from_bits(0x7543_4549), f32::from_bits(0x7543_4547));
    add(
        "former-u32-overflow-adjacent-parameter".into(),
        Vec2::ZERO,
        q * 2.0,
        Vec2::splat(huge),
        true,
        None,
        0.0,
    );
    add(
        "huge-known-interior".into(),
        Vec2::ZERO,
        Vec2::splat(2.0 * huge),
        Vec2::splat(huge),
        true,
        Some(1.0),
        0.0,
    );
    add(
        "huge-true-empty".into(),
        Vec2::ZERO,
        Vec2::splat(0.02 * huge),
        Vec2::splat(huge),
        false,
        Some(0.0),
        0.0,
    );
    add(
        "extreme-axis-ratio".into(),
        Vec2::ZERO,
        Vec2::new(0.2, 1.0),
        Vec2::new(huge, 1.0),
        true,
        None,
        0.0,
    );
    add(
        "huge-straight-endpoint-x".into(),
        Vec2::new(0.0, -huge),
        Vec2::splat(2.0 * huge),
        Vec2::splat(huge),
        true,
        Some(0.5),
        0.0,
    );
    add(
        "huge-straight-endpoint-y".into(),
        Vec2::new(-huge, 0.0),
        Vec2::splat(2.0 * huge),
        Vec2::splat(huge),
        true,
        Some(0.5),
        0.0,
    );
    cases
}
