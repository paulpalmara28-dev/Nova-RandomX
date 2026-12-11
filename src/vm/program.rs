use super::instruction::VmInstruction;

pub const PROGRAM_SIZE_V1: usize = 256;
pub const PROGRAM_SIZE_V2: usize = 384;
pub const PROGRAM_ENTROPY_WORDS: usize = 16;
pub const PROGRAM_ENTROPY_BYTES: usize = PROGRAM_ENTROPY_WORDS * 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramVersion {
    V1,
    V2,
}

impl ProgramVersion {
    pub const fn instruction_count(self) -> usize {
        match self {
            Self::V1 => PROGRAM_SIZE_V1,
            Self::V2 => PROGRAM_SIZE_V2,
        }
    }

    pub const fn byte_count(self) -> usize {
        PROGRAM_ENTROPY_BYTES + self.instruction_count() * VmInstruction::SIZE
    }
}

#[derive(Clone, Debug)]
pub struct VmProgram {
    pub version: ProgramVersion,
    pub entropy: [u64; PROGRAM_ENTROPY_WORDS],
    pub instructions: Vec<VmInstruction>,
}

impl VmProgram {
    pub fn decode(bytes: &[u8], version: ProgramVersion) -> Result<Self, String> {
        let expected = version.byte_count();

        if bytes.len() != expected {
            return Err(format!(
                "Tamano de programa incorrecto: {} bytes; esperados {}",
                bytes.len(),
                expected
            ));
        }

        let mut entropy = [0u64; PROGRAM_ENTROPY_WORDS];

        for (i, word) in entropy.iter_mut().enumerate() {
            let offset = i * 8;
            *word = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
        }

        let instructions = bytes[PROGRAM_ENTROPY_BYTES..]
            .chunks_exact(VmInstruction::SIZE)
            .map(|chunk| VmInstruction::decode(chunk.try_into().unwrap()))
            .collect();

        Ok(Self {
            version,
            entropy,
            instructions,
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>, String> {
        if self.instructions.len() != self.version.instruction_count() {
            return Err("Numero incorrecto de instrucciones".into());
        }

        let mut bytes = Vec::with_capacity(self.version.byte_count());

        for word in self.entropy {
            bytes.extend_from_slice(&word.to_le_bytes());
        }

        for instruction in &self.instructions {
            bytes.extend_from_slice(&instruction.encode());
        }

        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_program(version: ProgramVersion) {
        let size = version.byte_count();

        let bytes: Vec<u8> = (0..size)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
            .collect();

        let program = VmProgram::decode(&bytes, version).unwrap();

        assert_eq!(program.instructions.len(), version.instruction_count());

        assert_eq!(program.encode().unwrap(), bytes);
    }

    #[test]
    fn program_v1_roundtrip() {
        test_program(ProgramVersion::V1);
    }

    #[test]
    fn program_v2_roundtrip() {
        test_program(ProgramVersion::V2);
    }

    #[test]
    fn program_sizes() {
        assert_eq!(ProgramVersion::V1.byte_count(), 2176);
        assert_eq!(ProgramVersion::V2.byte_count(), 3200);
    }

    #[test]
    fn rejects_incorrect_length() {
        let bytes = vec![0u8; 100];

        assert!(VmProgram::decode(&bytes, ProgramVersion::V1).is_err());
    }

    #[test]
    fn entropy_is_little_endian() {
        let mut bytes = vec![0u8; ProgramVersion::V1.byte_count()];

        bytes[0..8].copy_from_slice(&0x0123456789abcdefu64.to_le_bytes());

        let program = VmProgram::decode(&bytes, ProgramVersion::V1).unwrap();

        assert_eq!(program.entropy[0], 0x0123456789abcdef);
    }
}
