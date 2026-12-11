use crate::crypto::aes::fill_aes_4rx4;
use crate::vm::program::{ProgramVersion, VmProgram};

pub const RANDOMX_V1_PROGRAM_COUNT: usize = 8;
pub const RANDOMX_V1_PROGRAM_SIZE: usize = 2176;

/// Genera un programa RandomX V1 a partir de una semilla de 64 bytes.
/// La semilla no se modifica: fill_aes_4rx4 inicializa su estado internamente.
pub fn generate_program_v1(seed: &[u8; 64]) -> Result<VmProgram, String> {
    let mut bytes = [0u8; RANDOMX_V1_PROGRAM_SIZE];

    fill_aes_4rx4(seed, &mut bytes)
        .map_err(|error| format!("Error generando programa AES: {error}"))?;

    VmProgram::decode(&bytes, ProgramVersion::V1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_program_has_official_v1_size() {
        let seed = [0u8; 64];
        let program = generate_program_v1(&seed).unwrap();

        assert_eq!(program.instructions.len(), 256);
        assert_eq!(program.encode().unwrap().len(), RANDOMX_V1_PROGRAM_SIZE);
    }

    #[test]
    fn generation_is_deterministic() {
        let seed = [42u8; 64];

        let first = generate_program_v1(&seed).unwrap();
        let second = generate_program_v1(&seed).unwrap();

        assert_eq!(first.encode(), second.encode());
    }

    #[test]
    fn different_seeds_generate_different_programs() {
        let first = generate_program_v1(&[0u8; 64]).unwrap();
        let second = generate_program_v1(&[1u8; 64]).unwrap();

        assert_ne!(first.encode(), second.encode());
    }
}

/// Serializa los 256 bytes del RegisterFile en orden RandomX V1.
pub fn serialize_register_file(registers: &crate::vm::registers::RegisterFile) -> [u8; 256] {
    let mut output = [0u8; 256];
    let mut offset = 0usize;

    for value in registers.r {
        output[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        offset += 8;
    }

    for group in [&registers.f, &registers.e, &registers.a] {
        for register in group {
            for bits in register.bits() {
                output[offset..offset + 8].copy_from_slice(&bits.to_le_bytes());
                offset += 8;
            }
        }
    }

    assert_eq!(offset, 256);
    output
}

/// Produce la semilla del siguiente programa RandomX.
pub fn next_program_seed_v1(registers: &crate::vm::registers::RegisterFile) -> [u8; 64] {
    let bytes = serialize_register_file(registers);
    crate::crypto::blake2b::blake2b_512(&bytes)
}

#[cfg(test)]
mod chain_seed_tests {
    use super::*;
    use crate::vm::registers::{FpuRegister, RegisterFile};

    #[test]
    fn serialized_register_file_has_correct_layout() {
        let mut registers = RegisterFile::new();

        registers.r[0] = 0x1122334455667788;
        registers.f[0] = FpuRegister::from_bits(0x1234, 0x5678);
        registers.e[0] = FpuRegister::from_bits(0x9abc, 0xdef0);
        registers.a[0] = FpuRegister::from_bits(0x1111, 0x2222);

        let bytes = serialize_register_file(&registers);

        assert_eq!(&bytes[0..8], &0x1122334455667788u64.to_le_bytes());

        assert_eq!(&bytes[64..72], &0x1234u64.to_le_bytes());
        assert_eq!(&bytes[128..136], &0x9abcu64.to_le_bytes());
        assert_eq!(&bytes[192..200], &0x1111u64.to_le_bytes());
        assert_eq!(bytes.len(), 256);
    }

    #[test]
    fn next_seed_is_deterministic() {
        let registers = RegisterFile::new();

        let a = next_program_seed_v1(&registers);
        let b = next_program_seed_v1(&registers);

        assert_eq!(a, b);
    }

    #[test]
    fn changing_register_changes_seed() {
        let mut registers = RegisterFile::new();

        let original = next_program_seed_v1(&registers);

        registers.r[3] = 123456789;

        let modified = next_program_seed_v1(&registers);

        assert_ne!(original, modified);
    }
}

#[cfg(test)]
mod first_program_differential_tests {
    use super::*;
    use crate::crypto::blake2b::blake2b_512;

    #[test]
    fn compare_first_program_with_cpp() {
        let seed = blake2b_512(b"This is a test");

        let mut program = [0u8; 2176];
        fill_aes_4rx4(&seed, &mut program).unwrap();

        let seed_hex: String = seed.iter().map(|b| format!("{b:02x}")).collect();

        let program_hex: String = program[..64].iter().map(|b| format!("{b:02x}")).collect();

        println!("RUST_SEED={seed_hex}");
        println!("RUST_PROGRAM_FIRST64={program_hex}");

        let expected = include_str!("../../tests/vectors/randomx_first_program_v1.hex").trim();

        let actual: String = program.iter().map(|byte| format!("{byte:02x}")).collect();

        assert_eq!(actual.len(), 4352);
        assert_eq!(actual, expected, "Programa RandomX diferente");

        println!("RANDOMX PROGRAM FULL: 2176/2176 bytes coinciden");

        assert_eq!(
            seed_hex,
            "152455751b73ac2167dd07ed8adeb4f40a1875bce1d64ca9bc5048f94a70d23ff7d26b86498c645a4c3d75c74aef7bbbaabfad29298ddc0da6d65f9ce8043577"
        );

        assert_eq!(
            program_hex,
            "96aed173798cebcf3a5877763dc3f02476294e47a0e434d9b33bd6c869eed1a8a7b9e140bfb2978705e5fdab785fa49afda1a0b0babeabd59ef209fe525dda94"
        );
    }
}
