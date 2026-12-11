use super::execute::{Instruction, Operation};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawInstruction {
    pub opcode: u8,
    pub dst: u8,
    pub src: u8,
    pub modifier: u8,
    pub immediate: u32,
}

impl RawInstruction {
    pub fn from_bytes(bytes: [u8; 8]) -> Self {
        Self {
            opcode: bytes[0],
            dst: bytes[1],
            src: bytes[2],
            modifier: bytes[3],
            immediate: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        }
    }

    pub fn to_bytes(self) -> [u8; 8] {
        let mut bytes = [0u8; 8];

        bytes[0] = self.opcode;
        bytes[1] = self.dst;
        bytes[2] = self.src;
        bytes[3] = self.modifier;

        bytes[4..8].copy_from_slice(&self.immediate.to_le_bytes());

        bytes
    }

    pub fn to_instruction(self) -> Result<Instruction, String> {
        if self.dst >= 8 || self.src >= 8 {
            return Err("Registro fuera de rango".into());
        }

        let operation = match self.opcode {
            0 => Operation::Sub,
            1 => Operation::Xor,
            2 => Operation::AddShift,
            3 => Operation::Mul,
            4 => Operation::RotateRight,

            5 | 7 | 9 => Operation::AddImmediate,
            6 | 8 | 10 => Operation::XorImmediate,

            11 => Operation::MulHigh,
            12 => Operation::SignedMulHigh,
            13 => Operation::MulReciprocal,

            _ => {
                return Err(format!("Opcode superscalar desconocido: {}", self.opcode));
            }
        };

        Ok(Instruction {
            operation,
            dst: self.dst as usize,
            src: self.src as usize,
            immediate: self.immediate,
            shift: ((self.modifier >> 2) & 3) as u32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_roundtrip() {
        let raw = RawInstruction {
            opcode: 2,
            dst: 3,
            src: 5,
            modifier: 12,
            immediate: 0x12345678,
        };

        let bytes = raw.to_bytes();

        assert_eq!(bytes, [2, 3, 5, 12, 0x78, 0x56, 0x34, 0x12]);

        assert_eq!(RawInstruction::from_bytes(bytes), raw);
    }

    #[test]
    fn accepts_all_official_opcodes() {
        for opcode in 0..14 {
            let raw = RawInstruction {
                opcode,
                dst: 0,
                src: 1,
                modifier: 0,
                immediate: 3,
            };

            assert!(raw.to_instruction().is_ok());
        }
    }

    #[test]
    fn rejects_invalid_opcode() {
        let raw = RawInstruction {
            opcode: 255,
            dst: 0,
            src: 1,
            modifier: 0,
            immediate: 0,
        };

        assert!(raw.to_instruction().is_err());
    }

    #[test]
    fn rejects_invalid_registers() {
        let raw = RawInstruction {
            opcode: 0,
            dst: 8,
            src: 1,
            modifier: 0,
            immediate: 0,
        };

        assert!(raw.to_instruction().is_err());
    }

    #[test]
    fn extracts_shift_bits() {
        for shift in 0..4 {
            let raw = RawInstruction {
                opcode: 2,
                dst: 0,
                src: 1,
                modifier: (shift << 2) | 3,
                immediate: 0,
            };

            assert_eq!(raw.to_instruction().unwrap().shift, shift as u32);
        }
    }
}
