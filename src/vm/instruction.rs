#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmInstruction {
    pub opcode: u8,
    pub dst: u8,
    pub src: u8,
    pub modifier: u8,
    pub immediate: u32,
}

impl VmInstruction {
    pub const SIZE: usize = 8;

    pub fn decode(bytes: [u8; 8]) -> Self {
        Self {
            opcode: bytes[0],
            dst: bytes[1],
            src: bytes[2],
            modifier: bytes[3],
            immediate: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        }
    }

    pub fn encode(self) -> [u8; 8] {
        let immediate = self.immediate.to_le_bytes();

        [
            self.opcode,
            self.dst,
            self.src,
            self.modifier,
            immediate[0],
            immediate[1],
            immediate[2],
            immediate[3],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_instruction_fields() {
        let bytes = [0x10, 0x03, 0x07, 0x42, 0x78, 0x56, 0x34, 0x12];

        let instruction = VmInstruction::decode(bytes);

        assert_eq!(instruction.opcode, 0x10);
        assert_eq!(instruction.dst, 3);
        assert_eq!(instruction.src, 7);
        assert_eq!(instruction.modifier, 0x42);
        assert_eq!(instruction.immediate, 0x12345678);
    }

    #[test]
    fn roundtrip_all_byte_values() {
        for value in 0u8..=255 {
            let bytes = [
                value,
                value.wrapping_add(1),
                value.wrapping_add(2),
                value.wrapping_add(3),
                value.wrapping_add(4),
                value.wrapping_add(5),
                value.wrapping_add(6),
                value.wrapping_add(7),
            ];

            assert_eq!(VmInstruction::decode(bytes).encode(), bytes);
        }
    }

    #[test]
    fn instruction_is_eight_bytes() {
        assert_eq!(std::mem::size_of::<VmInstruction>(), 8);
    }
}
