#![cfg(target_arch = "x86_64")]

use std::arch::asm;
use std::arch::x86_64::{
    __m128d, _mm_add_pd, _mm_div_pd, _mm_loadu_pd, _mm_mul_pd, _mm_sqrt_pd, _mm_storeu_pd,
    _mm_sub_pd,
};

pub(crate) const RANDOMX_MXCSR_DEFAULT: u32 = 0x9FC0;

#[inline]
fn read_mxcsr() -> u32 {
    let mut value = 0u32;
    unsafe {
        asm!(
            "stmxcsr [{ptr}]",
            ptr = in(reg) &mut value,
            options(nostack, preserves_flags)
        );
    }
    value
}

#[inline]
unsafe fn write_mxcsr(value: &u32) {
    unsafe {
        asm!(
            "ldmxcsr [{ptr}]",
            ptr = in(reg) value,
            options(nostack, preserves_flags)
        );
    }
}

struct MxcsrGuard {
    previous: u32,
}

impl MxcsrGuard {
    fn new(mode: u32) -> Self {
        assert!(mode < 4);

        let previous = read_mxcsr();
        let target = RANDOMX_MXCSR_DEFAULT | (mode << 13);

        unsafe {
            write_mxcsr(&target);
        }

        Self { previous }
    }
}

impl Drop for MxcsrGuard {
    fn drop(&mut self) {
        unsafe {
            write_mxcsr(&self.previous);
        }
    }
}

#[inline(never)]
pub fn add_f64x2(a: [f64; 2], b: [f64; 2], mode: u32) -> [f64; 2] {
    let _guard = MxcsrGuard::new(mode);
    let mut result = [0.0f64; 2];

    unsafe {
        let x: __m128d = _mm_loadu_pd(a.as_ptr());
        let y: __m128d = _mm_loadu_pd(b.as_ptr());
        let z = _mm_add_pd(x, y);
        _mm_storeu_pd(result.as_mut_ptr(), z);
    }

    result
}

#[inline(never)]
pub fn sub_f64x2(a: [f64; 2], b: [f64; 2], mode: u32) -> [f64; 2] {
    let _guard = MxcsrGuard::new(mode);
    let mut result = [0.0f64; 2];

    unsafe {
        let x = _mm_loadu_pd(a.as_ptr());
        let y = _mm_loadu_pd(b.as_ptr());
        let z = _mm_sub_pd(x, y);
        _mm_storeu_pd(result.as_mut_ptr(), z);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxcsr_restored_after_operations() {
        let before = read_mxcsr();

        let _ = add_f64x2([1.0, 2.0], [3.0, 4.0], 1);
        assert_eq!(read_mxcsr(), before);

        let _ = sub_f64x2([5.0, 6.0], [1.0, 2.0], 2);
        assert_eq!(read_mxcsr(), before);
    }

    #[test]
    fn four_rounding_modes() {
        let half_ulp = f64::from_bits(0x3ca0000000000000);

        let expected = [
            1.0f64.to_bits(),
            1.0f64.to_bits(),
            1.0f64.next_up().to_bits(),
            1.0f64.to_bits(),
        ];

        for mode in 0..4 {
            let result = add_f64x2([1.0, 1.0], [half_ulp, half_ulp], mode);

            assert_eq!(
                result[0].to_bits(),
                expected[mode as usize],
                "Modo de redondeo incorrecto: {mode}"
            );
        }
    }

    #[test]
    fn basic_arithmetic() {
        assert_eq!(add_f64x2([1.5, -2.0], [2.5, 1.0], 0), [4.0, -1.0]);

        assert_eq!(sub_f64x2([5.0, 3.0], [2.0, 4.0], 0), [3.0, -1.0]);
    }
}

#[cfg(test)]
mod official_reference_tests {
    use super::*;
    use std::fs;

    #[test]
    fn matches_official_randomx_sse2_arithmetic() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/randomx_sse2_arithmetic.txt"
        );

        let content = fs::read_to_string(path).expect("No se encontraron los vectores SSE2");

        let mut compared = 0usize;

        for (line_number, line) in content.lines().enumerate() {
            let fields: Vec<&str> = line.split_whitespace().collect();

            assert_eq!(
                fields.len(),
                8,
                "Formato incorrecto en linea {}",
                line_number + 1
            );

            let operation: u32 = fields[0].parse().unwrap();
            let mode: u32 = fields[1].parse().unwrap();

            let parse_bits =
                |index: usize| -> u64 { u64::from_str_radix(fields[index], 16).unwrap() };

            let a = [f64::from_bits(parse_bits(2)), f64::from_bits(parse_bits(3))];

            let b = [f64::from_bits(parse_bits(4)), f64::from_bits(parse_bits(5))];

            let expected = [parse_bits(6), parse_bits(7)];

            let actual = match operation {
                0 => add_f64x2(a, b, mode),
                1 => sub_f64x2(a, b, mode),
                _ => panic!("Operacion invalida"),
            };

            for lane in 0..2 {
                assert_eq!(
                    actual[lane].to_bits(),
                    expected[lane],
                    "Diferencia SSE2: linea {}, operacion {}, modo {}, lane {}",
                    line_number + 1,
                    operation,
                    mode,
                    lane
                );
            }

            compared += 1;
        }

        assert_eq!(compared, 512);

        println!(
            "RANDOMX SSE2 OFICIAL: {} vectores, {} resultados binarios coinciden",
            compared,
            compared * 2
        );
    }
}

#[inline(never)]
pub fn mul_f64x2(a: [f64; 2], b: [f64; 2], mode: u32) -> [f64; 2] {
    let _guard = MxcsrGuard::new(mode);
    let mut result = [0.0f64; 2];

    unsafe {
        let x = _mm_loadu_pd(a.as_ptr());
        let y = _mm_loadu_pd(b.as_ptr());
        let z = _mm_mul_pd(x, y);
        _mm_storeu_pd(result.as_mut_ptr(), z);
    }

    result
}

#[inline(never)]
pub fn sqrt_f64x2(a: [f64; 2], mode: u32) -> [f64; 2] {
    let _guard = MxcsrGuard::new(mode);
    let mut result = [0.0f64; 2];

    unsafe {
        let x = _mm_loadu_pd(a.as_ptr());
        let z = _mm_sqrt_pd(x);
        _mm_storeu_pd(result.as_mut_ptr(), z);
    }

    result
}

#[cfg(test)]
mod mul_sqrt_tests {
    use super::*;

    #[test]
    fn multiplication() {
        let result = mul_f64x2([2.0, -3.0], [4.0, 5.0], 0);

        assert_eq!(result, [8.0, -15.0]);
    }

    #[test]
    fn square_root() {
        let result = sqrt_f64x2([4.0, 9.0], 0);
        assert_eq!(result, [2.0, 3.0]);
    }

    #[test]
    fn restores_mxcsr() {
        let before = read_mxcsr();

        for mode in 0..4 {
            let _ = mul_f64x2([1.5, 2.5], [3.5, 4.5], mode);
            let _ = sqrt_f64x2([2.0, 3.0], mode);
            assert_eq!(read_mxcsr(), before);
        }
    }

    #[test]
    fn sqrt_respects_rounding() {
        let down = sqrt_f64x2([2.0, 2.0], 1);
        let up = sqrt_f64x2([2.0, 2.0], 2);

        assert!(down[0] < up[0]);
        assert_eq!(down[0].next_up().to_bits(), up[0].to_bits());
    }
}

#[inline(never)]
pub fn div_f64x2(a: [f64; 2], b: [f64; 2], mode: u32) -> [f64; 2] {
    let _guard = MxcsrGuard::new(mode);
    let mut result = [0.0f64; 2];

    unsafe {
        let x = _mm_loadu_pd(a.as_ptr());
        let y = _mm_loadu_pd(b.as_ptr());
        let z = _mm_div_pd(x, y);
        _mm_storeu_pd(result.as_mut_ptr(), z);
    }

    result
}

#[cfg(test)]
mod division_tests {
    use super::*;

    #[test]
    fn division_basic() {
        assert_eq!(div_f64x2([12.0, -20.0], [3.0, 4.0], 0), [4.0, -5.0]);
    }

    #[test]
    fn division_restores_mxcsr() {
        let before = read_mxcsr();

        for mode in 0..4 {
            let _ = div_f64x2([1.0, -1.0], [3.0, 7.0], mode);
            assert_eq!(read_mxcsr(), before);
        }
    }

    #[test]
    fn division_respects_rounding() {
        let down = div_f64x2([1.0, 1.0], [3.0, 3.0], 1);
        let up = div_f64x2([1.0, 1.0], [3.0, 3.0], 2);

        assert!(down[0] < up[0]);
        assert_eq!(down[0].next_up().to_bits(), up[0].to_bits());
    }
}

#[cfg(test)]
mod differential_rounding_tests {
    use super::*;

    #[test]
    fn all_four_rounding_modes_are_effective() {
        let a = [1.0f64, 1.0f64];
        let b = [2f64.powi(-53), 2f64.powi(-53)];

        let expected = [
            0x3ff0000000000000u64,
            0x3ff0000000000000u64,
            0x3ff0000000000001u64,
            0x3ff0000000000000u64,
        ];

        for mode in 0..4u32 {
            let result = add_f64x2(a, b, mode);

            for lane in 0..2 {
                let actual = result[lane].to_bits();

                println!(
                    "MXCSR mode={} lane={} actual={:016x} expected={:016x}",
                    mode, lane, actual, expected[mode as usize]
                );

                assert_eq!(
                    actual, expected[mode as usize],
                    "Redondeo incorrecto: mode={}, lane={}",
                    mode, lane
                );
            }
        }
    }
}
