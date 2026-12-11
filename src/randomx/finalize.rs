use crate::crypto::aes::hash_aes_1rx4;
use crate::crypto::blake2b::blake2b;
use crate::randomx::program_chain::serialize_register_file;
use crate::vm::registers::{FpuRegister, RegisterFile};
use crate::vm::scratchpad::Scratchpad;

pub fn finalize_hash_v1(
    registers: &mut RegisterFile,
    scratchpad: &Scratchpad,
) -> Result<[u8; 32], String> {
    let aes_result = hash_aes_1rx4(scratchpad.as_bytes()).map_err(|error| error.to_string())?;

    for (index, chunk) in aes_result.chunks_exact(16).enumerate() {
        let lo = u64::from_le_bytes(chunk[0..8].try_into().unwrap());

        let hi = u64::from_le_bytes(chunk[8..16].try_into().unwrap());

        registers.a[index] = FpuRegister::from_bits(lo, hi);
    }

    let serialized = serialize_register_file(registers);
    let digest = blake2b(&serialized, 32);

    digest
        .try_into()
        .map_err(|_| "Longitud de hash final incorrecta".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_hash_is_32_bytes_and_deterministic() {
        let scratchpad = Scratchpad::new();

        let mut first = RegisterFile::new();
        let mut second = RegisterFile::new();

        let a = finalize_hash_v1(&mut first, &scratchpad).unwrap();
        let b = finalize_hash_v1(&mut second, &scratchpad).unwrap();

        assert_eq!(a, b);
        assert_eq!(a.len(), 32);
    }

    #[test]
    fn final_hash_depends_on_registers() {
        let scratchpad = Scratchpad::new();

        let mut first = RegisterFile::new();
        let mut second = RegisterFile::new();

        second.r[0] = 12345;

        let a = finalize_hash_v1(&mut first, &scratchpad).unwrap();
        let b = finalize_hash_v1(&mut second, &scratchpad).unwrap();

        assert_ne!(a, b);
    }
}
