use super::blake2b::blake2b;

pub fn blake2b_long(input: &[u8], output_len: usize) -> Vec<u8> {
    assert!(output_len > 0, "La longitud debe ser mayor que cero");
    assert!(
        output_len <= u32::MAX as usize,
        "La longitud supera el límite de Argon2"
    );

    let mut initial_input = Vec::with_capacity(4 + input.len());
    initial_input.extend_from_slice(&(output_len as u32).to_le_bytes());
    initial_input.extend_from_slice(input);

    if output_len <= 64 {
        return blake2b(&initial_input, output_len);
    }

    let mut output = Vec::with_capacity(output_len);
    let mut buffer = blake2b(&initial_input, 64);

    output.extend_from_slice(&buffer[..32]);

    let mut remaining = output_len - 32;

    while remaining > 64 {
        buffer = blake2b(&buffer, 64);
        output.extend_from_slice(&buffer[..32]);
        remaining -= 32;
    }

    buffer = blake2b(&buffer, remaining);
    output.extend_from_slice(&buffer);

    assert_eq!(output.len(), output_len);
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_lengths() {
        for len in [1, 16, 32, 64, 65, 128, 256, 1024] {
            let output = blake2b_long(b"DEEPHASH", len);
            assert_eq!(output.len(), len);
        }
    }

    #[test]
    fn deterministic() {
        assert_eq!(
            blake2b_long(b"RandomX", 1024),
            blake2b_long(b"RandomX", 1024)
        );
    }

    #[test]
    fn different_lengths_produce_different_prefixes() {
        let a = blake2b_long(b"DEEPHASH", 128);
        let b = blake2b_long(b"DEEPHASH", 256);

        assert_ne!(&a[..32], &b[..32]);
    }
}

#[cfg(test)]
mod official_reference_tests {
    use super::*;

    #[test]
    fn matches_randomx_blake2b_long() {
        let vectors = include_str!("../../tests/vectors/randomx_blake2b_long.txt");

        let mut count = 0;

        for line in vectors.lines() {
            let (len_text, expected) = line.split_once(' ').expect("Vector inválido");

            let len: usize = len_text.parse().unwrap();
            let actual = blake2b_long(b"DEEPHASH", len);

            let actual_hex: String = actual.iter().map(|byte| format!("{byte:02x}")).collect();

            assert_eq!(actual_hex, expected, "Diferencia en longitud {len}");

            count += 1;
        }

        assert_eq!(count, 8);
    }
}
