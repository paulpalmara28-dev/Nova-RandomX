/// Reproduce randomx_reciprocal() de RandomX.
/// El divisor debe ser distinto de cero y no ser potencia de dos.
pub fn randomx_reciprocal(divisor: u32) -> u64 {
    assert!(divisor != 0, "El divisor no puede ser cero");
    assert!(
        !divisor.is_power_of_two(),
        "El divisor no puede ser potencia de dos"
    );

    let divisor = divisor as u64;
    let p2exp63 = 1u64 << 63;

    let q = p2exp63 / divisor;
    let r = p2exp63 % divisor;

    let shift = 64 - divisor.leading_zeros();

    (q << shift).wrapping_add((r << shift) / divisor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_randomx_official_vectors() {
        let vectors = [
            (3, 12297829382473034410u64),
            (13, 11351842506898185609),
            (33, 17887751829051686415),
            (65537, 18446462603027742720),
            (15000001, 10316166306300415204),
            (3845182035, 10302264209224146340),
            (0xffffffff, 9223372039002259456),
        ];

        for (divisor, expected) in vectors {
            assert_eq!(
                randomx_reciprocal(divisor),
                expected,
                "Error con divisor {divisor}"
            );
        }
    }

    #[test]
    #[should_panic]
    fn rejects_zero() {
        randomx_reciprocal(0);
    }

    #[test]
    #[should_panic]
    fn rejects_power_of_two() {
        randomx_reciprocal(16);
    }
}
