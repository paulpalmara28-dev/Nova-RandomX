#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstructionType {
    Other,
    MulHigh,
    SignedMulHigh,
    MulReciprocal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderBuffer {
    pub index: usize,
    pub slots: &'static [u8],
}

pub const BUFFERS: [DecoderBuffer; 6] = [
    DecoderBuffer {
        index: 0,
        slots: &[4, 8, 4],
    },
    DecoderBuffer {
        index: 1,
        slots: &[7, 3, 3, 3],
    },
    DecoderBuffer {
        index: 2,
        slots: &[3, 7, 3, 3],
    },
    DecoderBuffer {
        index: 3,
        slots: &[4, 9, 3],
    },
    DecoderBuffer {
        index: 4,
        slots: &[4, 4, 4, 4],
    },
    DecoderBuffer {
        index: 5,
        slots: &[3, 3, 10],
    },
];

/// random_byte solo se consume cuando RandomX necesita
/// seleccionar una configuración aleatoria.
pub fn select_buffer<F>(
    previous: InstructionType,
    cycle: usize,
    mul_count: usize,
    mut next_byte: F,
) -> DecoderBuffer
where
    F: FnMut() -> u8,
{
    match previous {
        InstructionType::MulHigh | InstructionType::SignedMulHigh => BUFFERS[5],

        _ if mul_count < cycle + 1 => BUFFERS[4],

        InstructionType::MulReciprocal => {
            if next_byte() & 1 != 0 {
                BUFFERS[0]
            } else {
                BUFFERS[3]
            }
        }

        _ => BUFFERS[(next_byte() & 3) as usize],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_buffer_has_sixteen_bytes() {
        for buffer in BUFFERS {
            assert_eq!(buffer.slots.iter().map(|&x| x as usize).sum::<usize>(), 16);
        }
    }

    #[test]
    fn multiplication_saturation() {
        let buffer = select_buffer(InstructionType::Other, 5, 2, || {
            panic!("No debe consumir bytes")
        });
        assert_eq!(buffer.index, 4);
    }

    #[test]
    fn mul_high_forces_configuration() {
        let buffer = select_buffer(InstructionType::MulHigh, 0, 0, || {
            panic!("No debe consumir bytes")
        });
        assert_eq!(buffer.index, 5);
    }

    #[test]
    fn reciprocal_selects_expected_buffer() {
        assert_eq!(
            select_buffer(InstructionType::MulReciprocal, 0, 1, || 1).index,
            0
        );
        assert_eq!(
            select_buffer(InstructionType::MulReciprocal, 0, 1, || 0).index,
            3
        );
    }

    #[test]
    fn default_uses_two_low_bits() {
        for byte in 0..=255u8 {
            let buffer = select_buffer(InstructionType::Other, 0, 1, || byte);
            assert_eq!(buffer.index, (byte & 3) as usize);
        }
    }
}
