use crate::crypto::blake2b::blake2b;
use crate::crypto::blake2b_long::blake2b_long;

pub const ARGON2_VERSION: u32 = 0x13;
pub const ARGON2_D: u32 = 0;
pub const RANDOMX_MEMORY_KIB: u32 = 262_144;
pub const RANDOMX_ITERATIONS: u32 = 3;
pub const RANDOMX_SALT: &[u8] = b"RandomX\x03";

fn push_u32(buffer: &mut Vec<u8>, value: u32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn push_bytes(buffer: &mut Vec<u8>, bytes: &[u8]) {
    let len = u32::try_from(bytes.len()).expect("La entrada supera el límite u32");

    push_u32(buffer, len);
    buffer.extend_from_slice(bytes);
}

pub fn initial_hash(
    password: &[u8],
    salt: &[u8],
    lanes: u32,
    output_len: u32,
    memory_kib: u32,
    iterations: u32,
    version: u32,
    argon_type: u32,
) -> [u8; 64] {
    let mut input = Vec::new();

    push_u32(&mut input, lanes);
    push_u32(&mut input, output_len);
    push_u32(&mut input, memory_kib);
    push_u32(&mut input, iterations);
    push_u32(&mut input, version);
    push_u32(&mut input, argon_type);

    push_bytes(&mut input, password);
    push_bytes(&mut input, salt);

    // RandomX no utiliza secret ni associated data.
    push_u32(&mut input, 0);
    push_u32(&mut input, 0);

    let hash = blake2b(&input, 64);

    hash.try_into().expect("BLAKE2b debe devolver 64 bytes")
}

pub fn first_blocks(h0: &[u8; 64], lane: u32) -> ([u8; 1024], [u8; 1024]) {
    fn make_block(h0: &[u8; 64], index: u32, lane: u32) -> [u8; 1024] {
        let mut input = [0u8; 72];

        input[..64].copy_from_slice(h0);
        input[64..68].copy_from_slice(&index.to_le_bytes());
        input[68..72].copy_from_slice(&lane.to_le_bytes());

        blake2b_long(&input, 1024)
            .try_into()
            .expect("El bloque debe tener 1024 bytes")
    }

    (make_block(h0, 0, lane), make_block(h0, 1, lane))
}

pub fn randomx_initial_hash(key: &[u8], output_len: u32) -> [u8; 64] {
    initial_hash(
        key,
        RANDOMX_SALT,
        1,
        output_len,
        RANDOMX_MEMORY_KIB,
        RANDOMX_ITERATIONS,
        ARGON2_VERSION,
        ARGON2_D,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h0_is_deterministic() {
        let a = randomx_initial_hash(b"DEEPHASH", 32);
        let b = randomx_initial_hash(b"DEEPHASH", 32);
        assert_eq!(a, b);
    }

    #[test]
    fn different_keys_change_h0() {
        let a = randomx_initial_hash(b"DEEPHASH", 32);
        let b = randomx_initial_hash(b"RandomX", 32);
        assert_ne!(a, b);
    }

    #[test]
    fn first_blocks_are_distinct() {
        let h0 = randomx_initial_hash(b"DEEPHASH", 32);
        let (a, b) = first_blocks(&h0, 0);

        assert_ne!(a, b);
        assert_eq!(a.len(), 1024);
        assert_eq!(b.len(), 1024);
    }
}

#[cfg(test)]
mod randomx_initial_reference_tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn matches_randomx_initial_blocks() {
        let vectors = include_str!("../../tests/vectors/randomx_argon_init.txt");

        let lines: Vec<&str> = vectors.lines().collect();

        assert_eq!(lines.len(), 3, "Se esperaban 3 vectores");

        // RandomX utiliza context.outlen = 0.
        let h0 = randomx_initial_hash(b"DEEPHASH", 0);

        assert_eq!(to_hex(&h0), lines[0], "H0 no coincide con RandomX oficial");

        let (block0, block1) = first_blocks(&h0, 0);

        assert_eq!(to_hex(&block0), lines[1], "Bloque inicial 0 incorrecto");

        assert_eq!(to_hex(&block1), lines[2], "Bloque inicial 1 incorrecto");
    }
}
